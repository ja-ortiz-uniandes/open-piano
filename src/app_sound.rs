//! Takes the app's own sound back out of a recording.
//!
//! While a session records, the speakers may be playing the loaded score, the
//! metronome or the peer's notes, and the microphone picks them up along with the
//! piano. In training data that is sound without a label. The app knows exactly
//! what it played, though, so instead of staying silent it keeps a copy
//! ([`AppTrack`]) and subtracts it from `audio.wav` once the session is closed.
//!
//! What reaches the microphone isn't that copy: it arrives late (output and input
//! buffering), colored by the speaker, and smeared by the room. All of that is one
//! linear filter, so [`fit`] looks for the filter that, applied to the copy,
//! explains as much of the recording as possible (least squares). The piano is
//! unrelated to the copy, so it averages out of the estimate and is what remains
//! after the subtraction, even when both play the same piece.
//!
//! Working on the finished recording rather than live is what makes this precise:
//! the estimate uses minutes of audio, and nothing here has a deadline.
//!
//! ## Clocks
//!
//! The speaker and the microphone may be different devices with slightly different
//! ideas of a second, which over minutes shifts the two signals by many
//! wavelengths. [`Clock`] measures each stream against the process-wide `Instant`
//! clock, and the copy is resampled onto the microphone's timeline before fitting.
//!
//! ## When it can't help
//!
//! With headphones the microphone hears nothing of the app, and subtracting a
//! filter fitted to noise would only add noise. So each filter must first prove
//! itself on audio it wasn't fitted to; otherwise the recording stays untouched.

use std::fs::{self, File};
use std::io::{self, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use rustfft::num_complex::Complex;
use rustfft::{Fft, FftPlanner};

type C64 = Complex<f64>;

/// How long the filter is: the span of room echo it can reproduce. Longer catches
/// more of a reverberant room but needs more audio to pin down.
const FILTER_S: f64 = 0.25;
/// How far before the loudest arrival the filter starts.
const FILTER_LEAD_S: f64 = 0.03;
/// Where to look for the app's sound relative to when the output device said it
/// would play. Mostly late (Bluetooth speakers by a few hundred ms).
const DELAY_MIN_S: f64 = -0.2;
const DELAY_MAX_S: f64 = 0.8;
/// Sample rate of the coarse pass that finds the delay.
const COARSE_RATE: f64 = 6_000.0;
/// Longest stretch handled with a single filter. Bounds memory, and lets the
/// filter follow slow changes (something moved, clocks warming up).
const SEGMENT_S: f64 = 300.0;
/// Overlap over which one stretch's filter hands over to the next.
const FADE_S: f64 = 0.02;
/// How often the two halves of a stretch that check each other's filter alternate.
const HALVES_PERIOD_S: f64 = 16.0;
/// Diagonal loading and iteration count for the least-squares solver. Notes only
/// excite some frequencies, and this keeps the others at zero.
const RIDGE: f64 = 1e-4;
const SOLVER_STEPS: usize = 150;

/// A stream's timeline: which moment each of its samples belongs to. Fitted over
/// all buffers, so the scheduling jitter of single callbacks averages out.
#[derive(Clone)]
pub struct Clock {
    /// Index of the first sample on this timeline.
    pub start: u64,
    rate: f64,
    n: f64,
    mean_i: f64,
    mean_t: f64,
    var_i: f64,
    var_t: f64,
    cov: f64,
}

impl Clock {
    pub fn new(start: u64, rate: u32) -> Clock {
        Clock { start, rate: rate as f64, n: 0.0, mean_i: 0.0, mean_t: 0.0, var_i: 0.0, var_t: 0.0, cov: 0.0 }
    }

    /// Sample `index` was at time `t` (seconds, give or take some jitter).
    pub fn observe(&mut self, index: u64, t: f64) {
        self.n += 1.0;
        let di = index as f64 - self.mean_i;
        let dt = t - self.mean_t;
        self.mean_i += di / self.n;
        self.mean_t += dt / self.n;
        self.var_i += di * (index as f64 - self.mean_i);
        self.var_t += dt * (t - self.mean_t);
        self.cov += di * (t - self.mean_t);
    }

    /// Seconds per sample. A short stream can't tell drift from jitter, so the
    /// measured rate only counts as far as it is more certain than the assumption
    /// that devices are within about 100 ppm of what they claim.
    fn step(&self) -> f64 {
        let nominal = 1.0 / self.rate;
        if self.n < 10.0 || self.var_i <= 0.0 {
            return nominal;
        }
        let measured = self.cov / self.var_i;
        // Not a clock, but buffers arriving in bursts.
        if (measured / nominal - 1.0).abs() > 1e-3 {
            return nominal;
        }
        let noise = (self.var_t - measured * self.cov).max(0.0) / self.n;
        // Successive buffers' jitter isn't independent: assume 10x less evidence.
        let uncertainty = 10.0 * noise / self.var_i / (nominal * nominal);
        let prior = 1e-4f64.powi(2);
        nominal + (measured - nominal) * prior / (prior + uncertainty)
    }

    fn time_of(&self, index: f64) -> f64 {
        self.mean_t + (index - self.mean_i) * self.step()
    }

    fn index_at(&self, t: f64) -> f64 {
        self.mean_i + (t - self.mean_t) / self.step()
    }
}

/// The app's own output during one session, as rendered. Raw samples in a
/// temporary file next to the recording, removed when this is dropped.
pub struct AppTrack {
    path: PathBuf,
    file: BufWriter<File>,
    len: u64,
    rate: u32,
    clocks: Vec<Clock>,
    failed: bool,
}

/// A buffer this far from where its stream should be starts a new timeline: the
/// output device was replaced, or buffers went missing.
const CLOCK_JUMP_S: f64 = 0.15;

impl AppTrack {
    pub fn create(dir: &Path) -> io::Result<AppTrack> {
        let path = dir.join("app_sound.tmp");
        let file = BufWriter::new(File::create(&path)?);
        Ok(AppTrack { path, file, len: 0, rate: 0, clocks: Vec::new(), failed: false })
    }

    /// Append a rendered buffer whose first sample plays at `t`.
    pub fn push(&mut self, samples: &[f32], rate: u32, t: f64) {
        if self.failed || rate == 0 {
            return;
        }
        let expected = self.clocks.last().map(|c| c.mean_t + (self.len as f64 - c.mean_i) / c.rate);
        if self.rate != rate || expected.is_none_or(|e| (e - t).abs() > CLOCK_JUMP_S) {
            self.clocks.push(Clock::new(self.len, rate));
            self.rate = rate;
        }
        if let Some(clock) = self.clocks.last_mut() {
            clock.observe(self.len, t);
        }
        for s in samples {
            if self.file.write_all(&s.to_le_bytes()).is_err() {
                // Disk full. What is on disk still lines up up to here.
                self.failed = true;
                return;
            }
        }
        self.len += samples.len() as u64;
    }

    /// The app's sound as it was at `t0`, `t0 + step`, ... (zero where unknown).
    fn at_times(&self, file: &mut File, t0: f64, step: f64, count: usize) -> io::Result<Vec<f32>> {
        let mut out = vec![0.0f32; count];
        for (k, clock) in self.clocks.iter().enumerate() {
            let end = self.clocks.get(k + 1).map_or(self.len, |next| next.start);
            let ratio = step / clock.step();
            let first = clock.index_at(t0);
            // Output range whose source position falls inside this timeline.
            let lo = ((clock.start as f64 - first) / ratio).ceil().clamp(0.0, count as f64) as usize;
            let hi = ((end as f64 - first) / ratio).ceil().clamp(0.0, count as f64) as usize;
            if lo >= hi {
                continue;
            }
            let from = first + lo as f64 * ratio;
            let margin = resample_margin(ratio);
            let read_from = (from - margin).max(clock.start as f64) as u64;
            let read_to = ((first + hi as f64 * ratio + margin) as u64).min(end);
            let mut bytes = vec![0u8; (read_to.saturating_sub(read_from) * 4) as usize];
            file.seek(SeekFrom::Start(read_from * 4))?;
            file.read_exact(&mut bytes)?;
            let source: Vec<f32> =
                bytes.as_chunks().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
            out[lo..hi].copy_from_slice(&resample(&source, from - read_from as f64, ratio, hi - lo));
        }
        Ok(out)
    }
}

impl Drop for AppTrack {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

/// What happened to the app's sound in a recording.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Outcome {
    /// The microphone didn't pick it up; `audio.wav` is untouched.
    NotHeard,
    /// `audio.wav` is the filtered recording, `audio_unfiltered.wav` the original.
    Filtered,
}

/// Remove `track` from the finished `audio.wav` in `dir`. `mic` holds the
/// recording's timelines, each with the sample index it ends at (samples outside
/// all of them are filled gaps). On an error the recording is left as it was.
pub fn remove(
    dir: &Path,
    mic: &[(Clock, u64)],
    mut track: AppTrack,
) -> Result<Outcome, Box<dyn std::error::Error>> {
    track.file.flush()?;
    let mut app_file = File::open(&track.path)?;
    let recording = dir.join("audio.wav");
    let filtered = dir.join("audio_filtered.tmp");

    let mut reader = hound::WavReader::new(BufReader::new(File::open(&recording)?))?;
    let spec = reader.spec();
    let total = reader.duration() as u64;
    let rate = spec.sample_rate as f64;
    let mut writer = hound::WavWriter::create(&filtered, spec)?;
    let mut heard = false;

    let result = (|| -> Result<(), Box<dyn std::error::Error>> {
        let fade = (FADE_S * rate) as usize;
        let longest = (SEGMENT_S * rate) as u64;
        let mut at = 0u64;
        // The previous stretch's estimate, continued past its end for the fade.
        let mut tail: Vec<f32> = Vec::new();
        while at < total {
            // The timeline `at` is on and where to stop: its end, a change on the
            // app's side, or the length limit.
            let clock = mic.iter().find(|(c, end)| c.start <= at && at < *end);
            let mut end = match clock {
                Some((_, end)) => (*end).min(total),
                None => mic.iter().map(|(c, _)| c.start).filter(|&s| s > at).min().unwrap_or(total).min(total),
            };
            if let Some((clock, _)) = clock {
                for app in &track.clocks {
                    let change = clock.index_at(app.time_of(app.start as f64)).max(0.0) as u64;
                    if change > at {
                        end = end.min(change);
                    }
                }
                // Not leaving a tiny remainder, which would be too short to fit.
                if end - at > longest + longest / 4 {
                    end = at + longest;
                }
            }

            reader.seek(at as u32)?;
            let count = (end - at) as usize;
            let mut audio =
                reader.samples::<f32>().take(count).collect::<Result<Vec<f32>, hound::Error>>()?;
            let mut estimate = Vec::new();
            if let Some((clock, _)) = clock {
                let before = ((DELAY_MAX_S + FILTER_S + 0.1) * rate) as usize;
                let after = ((FILTER_LEAD_S - DELAY_MIN_S + 0.1) * rate) as usize + fade;
                let app = track.at_times(
                    &mut app_file,
                    clock.time_of(at as f64 - before as f64),
                    clock.step(),
                    before + count + after,
                )?;
                if let Some(filter) = fit(&app, before, &audio, rate) {
                    heard = true;
                    estimate = filter.apply(&app, before, count + fade);
                }
            }
            for (i, s) in audio.iter_mut().enumerate() {
                let new = estimate.get(i).copied().unwrap_or(0.0);
                let old = tail.get(i).copied().unwrap_or(0.0);
                *s -= if i < fade && at > 0 && clock.is_some() {
                    let mix = i as f32 / fade as f32;
                    old + (new - old) * mix
                } else {
                    new
                };
                writer.write_sample(*s)?;
            }
            tail = estimate.split_off(estimate.len().min(count));
            at = end;
        }
        Ok(())
    })();

    let finished = result.and_then(|()| Ok(writer.finalize()?));
    if finished.is_err() || !heard {
        let _ = fs::remove_file(&filtered);
        return finished.map(|()| Outcome::NotHeard);
    }
    let original = dir.join("audio_unfiltered.wav");
    fs::rename(&recording, &original)?;
    if let Err(e) = fs::rename(&filtered, &recording) {
        let _ = fs::rename(&original, &recording);
        let _ = fs::remove_file(&filtered);
        return Err(e.into());
    }
    Ok(Outcome::Filtered)
}

/// The path from the app's output to the microphone: `taps[k]` is how strongly the
/// output from `delay + k` samples ago arrives.
struct Filter {
    delay: i64,
    taps: Vec<f64>,
}

impl Filter {
    /// What the microphone hears of `app` in `count` samples from `app[origin]` on.
    fn apply(&self, app: &[f32], origin: usize, count: usize) -> Vec<f32> {
        let blocks = Blocks::new(self.taps.len());
        let spectrum = blocks.transform(self.taps.iter().copied());
        let mut out = Vec::with_capacity(count);
        while out.len() < count {
            let mut x = blocks.app_block(app, origin as i64 + out.len() as i64, self.delay);
            for (x, h) in x.iter_mut().zip(&spectrum) {
                *x *= h;
            }
            blocks.inverse.process(&mut x);
            let take = blocks.step.min(count - out.len());
            out.extend(x[blocks.taps - 1..][..take].iter().map(|v| (v.re / blocks.size as f64) as f32));
        }
        out
    }
}

/// Find the filter that best explains `mic` from `app`, where `mic[0]` and
/// `app[origin]` are simultaneous. `None` if the microphone doesn't hear the app.
fn fit(app: &[f32], origin: usize, mic: &[f32], rate: f64) -> Option<Filter> {
    if app.iter().all(|&s| s == 0.0) {
        return None;
    }
    // Coarse pass at a low rate, over every plausible delay.
    let ratio = rate / COARSE_RATE;
    let coarse_mic = resample(mic, 0.0, ratio, (mic.len() as f64 / ratio) as usize);
    let coarse_origin = (origin as f64 / ratio) as usize;
    let coarse_app = resample(
        app,
        origin as f64 - coarse_origin as f64 * ratio,
        ratio,
        (app.len() as f64 / ratio) as usize,
    );
    let first = (DELAY_MIN_S * COARSE_RATE) as i64;
    let taps = ((DELAY_MAX_S - DELAY_MIN_S) * COARSE_RATE) as usize;
    let coarse = Stats::measure(&coarse_app, coarse_origin, &coarse_mic, first, taps, COARSE_RATE);
    let response = (&coarse[0] + &coarse[1]).solve();
    let loudest = (0..taps).max_by(|&a, &b| response[a].abs().total_cmp(&response[b].abs()))?;
    let arrival = (first + loudest as i64) as f64 / COARSE_RATE;

    // Full-rate pass around the arrival.
    let delay = ((arrival - FILTER_LEAD_S) * rate) as i64;
    let taps = (FILTER_S * rate) as usize;
    let [a, b] = Stats::measure(app, origin, mic, delay, taps, rate);
    // Fitted on one half, each filter has to make the *other* half quieter.
    if a.removed_by(&b.solve()) + b.removed_by(&a.solve()) <= 0.0 {
        return None;
    }
    Some(Filter { delay, taps: (&a + &b).solve() })
}

/// All that least squares needs to know about a stretch of audio.
struct Stats {
    /// How the app's sound correlates with itself, by lag.
    app: Vec<f64>,
    /// How the recording correlates with the app's sound, by lag from the delay.
    mic: Vec<f64>,
}

impl std::ops::Add for &Stats {
    type Output = Stats;
    fn add(self, other: &Stats) -> Stats {
        let sum = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a + b).collect();
        Stats { app: sum(&self.app, &other.app), mic: sum(&self.mic, &other.mic) }
    }
}

impl Stats {
    /// Measure two interleaved halves separately. They fade into each other (cosine
    /// and sine, whose squares add up to one) instead of being cut into blocks: with
    /// smooth, equally weighted signals the app's correlations are those of a real
    /// signal, without which the solver can blow up on notes cut in half.
    fn measure(app: &[f32], origin: usize, mic: &[f32], delay: i64, taps: usize, rate: f64) -> [Stats; 2] {
        let blocks = Blocks::new(taps);
        let period = HALVES_PERIOD_S.min(mic.len() as f64 / rate / 2.0);
        let turn = std::f64::consts::TAU / (period * rate);
        [f64::cos, f64::sin].map(|half| {
            let weight = |i: usize| {
                let edge = i.min(mic.len() - i) as f64 / taps as f64;
                half(i as f64 * turn) * edge.min(1.0)
            };
            let app: Vec<f32> = (0..mic.len())
                .map(|i| (sample(app, (origin + i) as i64 - delay) * weight(i)) as f32)
                .collect();
            let mut stats = Stats { app: vec![0.0; taps], mic: vec![0.0; taps] };
            for start in (0..mic.len()).step_by(blocks.step) {
                let x = blocks.app_block(&app, start as i64, 0);
                if x.iter().all(|v| v.norm_sqr() == 0.0) {
                    continue;
                }
                // Both correlations are real, so one transform does the two at once.
                let mut both: Vec<C64> = (start..mic.len().min(start + blocks.step))
                    .map(|i| C64::new(mic[i] as f64 * weight(i), app[i] as f64))
                    .collect();
                both.resize(blocks.size, C64::default());
                blocks.forward.process(&mut both);
                let mut product: Vec<C64> = both.iter().zip(&x).map(|(b, x)| b.conj() * x).collect();
                blocks.inverse.process(&mut product);
                for lag in 0..taps {
                    let c = product[taps - 1 - lag] / blocks.size as f64;
                    stats.mic[lag] += c.re;
                    stats.app[lag] -= c.im;
                }
            }
            stats
        })
    }

    /// Conjugate gradients on the normal equations (a symmetric Toeplitz system,
    /// so multiplying by it is a convolution).
    fn solve(&self) -> Vec<f64> {
        let mut x = vec![0.0; self.mic.len()];
        let mut residual = self.mic.clone();
        let mut size = dot(&residual, &residual);
        let done = size * 1e-16;
        if size == 0.0 || self.app[0] <= 0.0 {
            return x;
        }
        let matrix = Toeplitz::new(&self.app, RIDGE * self.app[0]);
        let mut direction = residual.clone();
        for _ in 0..SOLVER_STEPS {
            let image = matrix.times(&direction);
            let step = size / dot(&direction, &image);
            for i in 0..x.len() {
                x[i] += step * direction[i];
                residual[i] -= step * image[i];
            }
            let next = dot(&residual, &residual);
            if next <= done {
                break;
            }
            for (d, r) in direction.iter_mut().zip(&residual) {
                *d = r + next / size * *d;
            }
            size = next;
        }
        x
    }

    /// How much energy subtracting `taps` would take out of this audio (negative
    /// if it would add some).
    fn removed_by(&self, taps: &[f64]) -> f64 {
        if self.app[0] <= 0.0 {
            return 0.0;
        }
        2.0 * dot(taps, &self.mic) - dot(taps, &Toeplitz::new(&self.app, 0.0).times(taps))
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn sample(app: &[f32], index: i64) -> f64 {
    usize::try_from(index).ok().and_then(|i| app.get(i)).copied().unwrap_or(0.0) as f64
}

/// Block-wise convolution with a filter of a given length.
struct Blocks {
    taps: usize,
    size: usize,
    /// New samples per block.
    step: usize,
    forward: Arc<dyn Fft<f64>>,
    inverse: Arc<dyn Fft<f64>>,
}

impl Blocks {
    fn new(taps: usize) -> Blocks {
        let size = (taps * 5 / 2).next_power_of_two();
        let mut planner = FftPlanner::new();
        Blocks {
            taps,
            size,
            step: size - taps + 1,
            forward: planner.plan_fft_forward(size),
            inverse: planner.plan_fft_inverse(size),
        }
    }

    fn transform(&self, values: impl Iterator<Item = f64>) -> Vec<C64> {
        let mut out: Vec<C64> = values.map(|v| C64::new(v, 0.0)).collect();
        out.resize(self.size, C64::default());
        self.forward.process(&mut out);
        out
    }

    /// Spectrum of everything in `app` that a filter with this delay needs for the
    /// block of output starting at `app[at]`.
    fn app_block(&self, app: &[f32], at: i64, delay: i64) -> Vec<C64> {
        let start = at - delay - (self.taps as i64 - 1);
        self.transform((0..self.size as i64).map(|i| sample(app, start + i)))
    }
}

/// A symmetric Toeplitz matrix given by its first column.
struct Toeplitz {
    diagonal: f64,
    spectrum: Vec<C64>,
    forward: Arc<dyn Fft<f64>>,
    inverse: Arc<dyn Fft<f64>>,
}

impl Toeplitz {
    fn new(column: &[f64], extra_diagonal: f64) -> Toeplitz {
        let size = (column.len() * 2).next_power_of_two();
        let mut planner = FftPlanner::new();
        let (forward, inverse) = (planner.plan_fft_forward(size), planner.plan_fft_inverse(size));
        let mut spectrum = vec![C64::default(); size];
        for (i, &v) in column.iter().enumerate() {
            spectrum[i].re = v;
            spectrum[(size - i) % size].re = v;
        }
        forward.process(&mut spectrum);
        Toeplitz { diagonal: extra_diagonal, spectrum, forward, inverse }
    }

    fn times(&self, v: &[f64]) -> Vec<f64> {
        let size = self.spectrum.len();
        let mut work: Vec<C64> = v.iter().map(|&v| C64::new(v, 0.0)).collect();
        work.resize(size, C64::default());
        self.forward.process(&mut work);
        for (w, s) in work.iter_mut().zip(&self.spectrum) {
            *w *= s.re;
        }
        self.inverse.process(&mut work);
        v.iter().zip(&work).map(|(v, w)| w.re / size as f64 + self.diagonal * v).collect()
    }
}

/// Zero crossings of the interpolation kernel on each side, and how finely the
/// kernel is tabulated.
const KERNEL_REACH: usize = 16;
const KERNEL_STEPS: usize = 512;

/// How many source samples [`resample`] reads around each position.
fn resample_margin(ratio: f64) -> f64 {
    KERNEL_REACH as f64 * ratio.max(1.0) + 2.0
}

/// `count` samples of `source` at positions `from`, `from + ratio`, ... (zero
/// outside it), low-passed when that lowers the sample rate.
fn resample(source: &[f32], from: f64, ratio: f64, count: usize) -> Vec<f32> {
    // One side of a Blackman-windowed sinc, a little below the band edge.
    let kernel: Vec<f32> = (0..=KERNEL_REACH * KERNEL_STEPS + 1)
        .map(|i| {
            let x = i as f64 / KERNEL_STEPS as f64;
            let edge = std::f64::consts::PI * x;
            let w = edge / KERNEL_REACH as f64;
            if x >= KERNEL_REACH as f64 {
                return 0.0;
            }
            let band = 0.95;
            let sinc = if x == 0.0 { band } else { (edge * band).sin() / edge };
            (sinc * (0.42 + 0.5 * w.cos() + 0.08 * (2.0 * w).cos())) as f32
        })
        .collect();
    let scale = 1.0 / ratio.max(1.0);
    let reach = KERNEL_REACH as f64 / scale;
    (0..count)
        .map(|k| {
            let at = from + k as f64 * ratio;
            let lo = (at - reach).ceil().max(0.0) as usize;
            let hi = ((at + reach).floor() + 1.0).clamp(0.0, source.len() as f64) as usize;
            let mut sum = 0.0;
            for (i, s) in source.iter().enumerate().take(hi).skip(lo) {
                let x = ((i as f64 - at).abs() * scale) as f32 * KERNEL_STEPS as f32;
                let cell = (x as usize).min(kernel.len() - 2);
                let part = x - cell as f32;
                sum += s * (kernel[cell] + (kernel[cell + 1] - kernel[cell]) * part);
            }
            sum * scale as f32
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synth::{render, Channel};

    const RATE: u32 = 16_000;

    /// Repeatable noise in -1..1.
    struct Noise(u32);
    impl Noise {
        fn next(&mut self) -> f64 {
            self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (self.0 >> 8) as f64 / (1u32 << 23) as f64 - 1.0
        }
    }

    /// A tune as (start, length, note).
    fn tune(noise: &mut Noise, secs: f64) -> Vec<(f64, f64, u8)> {
        let scale = [48, 52, 55, 57, 60, 62, 64, 65, 67, 69, 71, 72];
        (1..(secs / 0.4) as usize - 2)
            .map(|k| (k as f64 * 0.4, 0.35, scale[(noise.next().abs() * 11.99) as usize]))
            .collect()
    }

    /// Something piano-like: stretched, separately decaying partials.
    fn piano(noise: &mut Noise, notes: &[(f64, f64, u8)], secs: f64) -> Vec<f64> {
        let mut out = vec![0.0; (secs * RATE as f64) as usize];
        for &(start, length, note) in notes {
            let pitch = 440.0 * 2f64.powf((note as f64 - 69.0) / 12.0);
            for k in 1..=8 {
                let k = k as f64;
                let freq = pitch * k * (1.0 + 3e-4 * k * k).sqrt();
                let phase = noise.next() * 3.14;
                let from = (start * RATE as f64) as usize;
                for (i, o) in out.iter_mut().enumerate().skip(from).take(RATE as usize) {
                    let t = (i - from) as f64 / RATE as f64;
                    let damp = (-(t - length).max(0.0) / 0.08).exp() * (-t * (0.5 + 0.35 * k)).exp();
                    *o += 0.06 / k * damp * (std::f64::consts::TAU * freq * t + phase).sin();
                }
            }
        }
        out
    }

    fn power(v: impl Iterator<Item = f64>) -> f64 {
        let (n, sum) = v.fold((0.0, 0.0), |(n, sum), v| (n + 1.0, sum + v * v));
        sum / n
    }

    struct Take {
        outcome: Outcome,
        /// The app's sound in the recording before and after, in dB relative to
        /// the piano.
        before: f64,
        after: f64,
        files: Vec<String>,
    }

    /// Record `secs` of piano while the app plays `app_notes`, then filter. The
    /// microphone hears the app `volume` loud, 130 ms late through a small room.
    /// The speaker's clock is 80 ppm fast, both streams' timestamps jitter, and at
    /// `new_speaker` seconds another output device with another rate takes over.
    fn take(name: &str, secs: f64, volume: f64, same_tune: bool, new_speaker: Option<f64>) -> Take {
        let dir = std::env::temp_dir().join(format!("open-piano-app-sound-{name}-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let mut noise = Noise(7);
        let app_notes = tune(&mut noise, secs);
        let piano_notes: Vec<_> = if same_tune {
            app_notes.iter().map(|&(t, l, n)| ((t + 0.03 * noise.next()).max(0.0), l, n)).collect()
        } else {
            tune(&mut noise, secs)
        };
        let piano = piano(&mut noise, &piano_notes, secs);

        let mut track = AppTrack::create(&dir).unwrap();
        let mut echo = vec![0.0; piano.len()];
        let parts = match new_speaker {
            Some(at) => vec![(0.0, at, 24_000), (at, secs, 22_050)],
            None => vec![(0.0, secs, 24_000)],
        };
        for (from, to, nominal) in parts {
            let true_rate = nominal as f64 * (1.0 + 80e-6);
            let played = render(true_rate as f32, to, &app_notes, Channel::Playback);
            let played = &played[(from * true_rate) as usize..];
            for (k, block) in played.chunks(256).enumerate() {
                let late = 0.004 * noise.next().abs();
                track.push(block, nominal, from + (k * 256) as f64 / true_rate + late);
            }
            let heard = resample(played, 0.0, true_rate / RATE as f64, ((to - from) * RATE as f64) as usize);
            for tap in 0..2_000 {
                let gain = match tap {
                    0 => 0.5,
                    _ => 0.03 * noise.next() * (-(tap as f64) / 500.0).exp(),
                };
                let shift = (from * RATE as f64) as usize + 2_080 + tap;
                for (e, h) in echo.iter_mut().skip(shift).zip(&heard) {
                    *e += volume * gain * *h as f64;
                }
            }
        }

        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: RATE,
            bits_per_sample: 32,
            sample_format: hound::SampleFormat::Float,
        };
        let mut wav = hound::WavWriter::create(dir.join("audio.wav"), spec).unwrap();
        for (e, p) in echo.iter().zip(&piano) {
            wav.write_sample((e + p + 1e-4 * noise.next()) as f32).unwrap();
        }
        wav.finalize().unwrap();
        let mut clock = Clock::new(0, RATE);
        for k in 1..piano.len() / 160 {
            clock.observe(k as u64 * 160, k as f64 * 0.01 + 0.004 * noise.next().abs());
        }

        let outcome = remove(&dir, &[(clock, piano.len() as u64)], track).unwrap();
        let mut files: Vec<String> =
            fs::read_dir(&dir).unwrap().map(|f| f.unwrap().file_name().into_string().unwrap()).collect();
        files.sort();
        let result = hound::WavReader::open(dir.join("audio.wav")).unwrap();
        let result: Vec<f64> = result.into_samples::<f32>().map(|s| s.unwrap() as f64).collect();
        fs::remove_dir_all(&dir).unwrap();
        assert_eq!(result.len(), piano.len());
        let level = |v: f64| 10.0 * (v / power(piano.iter().copied())).log10();
        Take {
            outcome,
            before: level(power(echo.iter().copied())),
            after: level(power(result.iter().zip(&piano).map(|(r, p)| r - p))),
            files,
        }
    }

    #[test]
    fn removes_the_app_and_keeps_the_piano() {
        let t = take("other", 60.0, 1.0, false, None);
        println!("{:.1} dB before, {:.1} dB after", t.before, t.after);
        assert_eq!(t.outcome, Outcome::Filtered);
        assert_eq!(t.files, ["audio.wav", "audio_unfiltered.wav"]);
        assert!(t.after < t.before - 17.0);
    }

    #[test]
    fn works_when_both_play_the_same_tune() {
        let t = take("same", 60.0, 1.0, true, None);
        println!("{:.1} dB before, {:.1} dB after", t.before, t.after);
        assert_eq!(t.outcome, Outcome::Filtered);
        assert!(t.after < t.before - 12.0);
    }

    #[test]
    fn follows_a_change_of_speaker() {
        let t = take("speaker", 80.0, 1.0, false, Some(41.3));
        println!("{:.1} dB before, {:.1} dB after", t.before, t.after);
        assert_eq!(t.outcome, Outcome::Filtered);
        assert!(t.after < t.before - 15.0);
    }

    #[test]
    fn leaves_the_recording_alone_with_headphones() {
        let t = take("headphones", 40.0, 0.0, true, None);
        println!("{:.1} dB after", t.after);
        assert_eq!(t.outcome, Outcome::NotHeard);
        assert_eq!(t.files, ["audio.wav"]);
    }
}
