//! Layer groups of a prefill step that runs several prompt passes
//! (`src/models/qwen/prefill_groups.hpp`): the step that captures prompt
//! checkpoints in place ends one pass at each boundary, and the host's layer
//! groups span the passes by their estimated time.

/// One scheduler prefill unit (`gufo_serve::sched::PREFILL_UNIT_TOKENS`),
/// which this crate does not depend on: a step of at most this many rows
/// runs unsplit beside decoders. A test keeps the two equal.
pub const PREFILL_UNIT_TOKENS: usize = 512;

/// The estimated time of one prompt pass of a prefill step.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct PrefillPassTime {
    /// All its layers, spread evenly over them.
    pub layers: f64,
    /// Work after its last layer, such as the draft's context injection,
    /// before the next pass can yield.
    pub end: f64,
}

/// Layers before which a prefill step of consecutive passes yields, one
/// ascending list per pass, so that `groups` layer groups take about equal
/// time (`PrefillYieldLayers`). A group may end inside one pass or span the
/// end of one and the start of the next. Layer zero yields before a pass
/// starts; the first pass never yields there.
pub fn prefill_yield_layers(
    passes: &[PrefillPassTime],
    layers: u32,
    groups: usize,
) -> Vec<Vec<u32>> {
    let mut result = vec![Vec::new(); passes.len()];
    let total: f64 = passes.iter().map(|pass| pass.layers + pass.end).sum();
    if groups < 2 || layers == 0 || !positive(total) {
        return result;
    }
    let mut pass = 0;
    let mut start = 0.0;
    for group in 1..groups {
        let target = total * group as f64 / groups as f64;
        while pass < passes.len() && target >= start + passes[pass].layers + passes[pass].end {
            start += passes[pass].layers + passes[pass].end;
            pass += 1;
        }
        if pass == passes.len() {
            break;
        }
        // The nearest yield: before one of this pass's layers, or at the
        // next pass's start, after this pass's end.
        let unit = passes[pass].layers / f64::from(layers);
        let into = target - start;
        let next = passes[pass].layers + passes[pass].end;
        let layer = if positive(unit) {
            // `std::lround` then the conversion to 32 bits, as C++ does.
            ((into / unit).round() as i64 as u32).min(layers - 1)
        } else {
            0
        };
        let mut owner = pass;
        let mut at = layer;
        if !positive(unit) || (into - f64::from(layer) * unit).abs() > next - into {
            owner += 1;
            if owner == passes.len() {
                continue;
            }
            at = 0;
        }
        if owner == 0 && at == 0 {
            continue;
        }
        let list = &mut result[owner];
        if list.last().is_none_or(|&last| last < at) {
            list.push(at);
        }
    }
    result
}

/// C++'s `x > 0`: false for NaN as well.
fn positive(x: f64) -> bool {
    x > 0.0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn passes(times: &[(f64, f64)]) -> Vec<PrefillPassTime> {
        times
            .iter()
            .map(|&(layers, end)| PrefillPassTime { layers, end })
            .collect()
    }

    /// The time between consecutive yields, over the passes in order. A
    /// pass's end belongs to the group running its last layer.
    fn group_times(passes: &[PrefillPassTime], layers: u32, yields: &[Vec<u32>]) -> Vec<f64> {
        let mut times = vec![0.0];
        for (pass, list) in passes.iter().zip(yields) {
            let mut next = 0;
            for layer in 0..layers {
                if list.get(next) == Some(&layer) {
                    times.push(0.0);
                    next += 1;
                }
                *times.last_mut().unwrap() += pass.layers / f64::from(layers);
            }
            *times.last_mut().unwrap() += pass.end;
        }
        times
    }

    fn check_shape(passes: &[PrefillPassTime], layers: u32, groups: usize) {
        let name = format!("passes {passes:?}, {groups} groups");
        let yields = prefill_yield_layers(passes, layers, groups);
        assert_eq!(yields.len(), passes.len(), "{name}: one list per pass");
        let mut count = 0;
        for (pass, list) in yields.iter().enumerate() {
            assert!(
                list.windows(2).all(|w| w[0] < w[1]),
                "{name}: layers must ascend"
            );
            assert!(
                list.last().is_none_or(|&last| last < layers),
                "{name}: layer in range"
            );
            assert!(
                pass != 0 || list.first() != Some(&0),
                "{name}: no yield before the step"
            );
            count += list.len();
        }
        assert!(count < groups.max(1), "{name}: more yields than groups");
        let mut total = 0.0;
        let mut step: f64 = 0.0;
        for pass in passes {
            total += pass.layers + pass.end;
            // The widest stretch without a yield point: a layer, or the last
            // layer and the pass's end.
            step = step.max(pass.layers / f64::from(layers) + pass.end);
        }
        // Every group boundary lands on the yield point nearest its share.
        let share = total / groups.max(1) as f64;
        for time in group_times(passes, layers, &yields) {
            assert!(
                time <= share + step * 1.000001,
                "{name}: a group exceeds its share by more than a stretch"
            );
        }
    }

    /// The runner's in-pass rules assume the scheduler's unit.
    #[test]
    fn the_prefill_unit_is_the_schedulers() {
        assert_eq!(PREFILL_UNIT_TOKENS, gufo_serve::sched::PREFILL_UNIT_TOKENS);
    }

    #[test]
    fn groups_spread_over_the_passes_by_time() {
        // The issue's prompt, priced as the runner prices it on UD-Q4_K_XL:
        // a 2,048-row FP16 pass, the 505 Q8_1 rows up to the stable boundary
        // and the five-row tail. The short passes cost more per row, so the
        // fifth group takes part of the 505-row pass, not all of it plus the
        // tail.
        assert_eq!(
            prefill_yield_layers(
                &passes(&[(3806.4, 0.0), (1256.25, 0.0), (131.25, 0.0)]),
                64,
                5
            ),
            vec![vec![17, 35, 52], vec![18], vec![]]
        );
        // DFlash2 injects each pass's rows into its draft after the pass;
        // the groups before that end shrink to make room for it.
        assert_eq!(
            prefill_yield_layers(
                &passes(&[(3806.4, 245.76), (1256.25, 60.6), (131.25, 0.6)]),
                64,
                5
            ),
            vec![vec![18, 37, 55], vec![18], vec![]]
        );
        // One pass of 64 layers in sixteen groups: a yield every four layers.
        assert_eq!(
            prefill_yield_layers(&passes(&[(1.0, 0.0)]), 64, 16),
            vec![(4..64).step_by(4).collect::<Vec<u32>>()]
        );
        assert_eq!(
            prefill_yield_layers(&passes(&[(3806.4, 0.0), (1268.0, 0.0)]), 64, 1),
            vec![Vec::<u32>::new(), Vec::new()],
            "one group never yields"
        );
        assert_eq!(
            prefill_yield_layers(&passes(&[(0.0, 0.0), (0.0, 0.0)]), 64, 4),
            vec![Vec::<u32>::new(), Vec::new()],
            "a step without cost never yields"
        );
    }

    #[test]
    fn every_shape_keeps_its_groups_near_their_share() {
        let shapes: [&[(f64, f64)]; 7] = [
            &[
                (131.25, 0.6),
                (3797.4, 245.2),
                (1256.25, 60.6),
                (131.25, 0.6),
            ],
            &[(1.0, 0.0), (1.0, 0.0)],
            &[(7492.8, 0.0), (122.25, 0.0)],
            &[(122.25, 0.0), (7492.8, 0.0)],
            &[(122.25, 500.0), (7492.8, 0.0)],
            &[
                (1470.0, 72.0),
                (1470.0, 72.0),
                (1470.0, 72.0),
                (1470.0, 72.0),
                (3172.8, 203.0),
            ],
            &[(3806.4, 245.76), (3806.4, 245.76)],
        ];
        for shape in shapes {
            for groups in 0..=16 {
                check_shape(&passes(shape), 64, groups);
            }
        }
    }
}
