//! Apple Silicon acceleration of the same locally verified ONNX models.
//! Detection produces a probability map. Recognition returns only the maximum
//! probability and index per time step, leaving all text decisions to the
//! ordinary CTC decoder. The direction classifier returns two probabilities
//! per line. Models without a validated device path stay on the CPU.

mod graph;

use super::{
    CLASSIFIER, Cut, DETECTOR, DType, Graph, KOREAN, Line, MULTILINGUAL, Prediction, Recognizer,
    Result, Tensor, finish_cut, read_cut, recognize, spread,
};
use objc2::rc::autoreleasepool;
use qppocr_core::device::{DeviceContext, DeviceKind, DeviceSession, ModelRole, SessionOptions};
use qppocr_metal::MetalContext;
use std::sync::{Arc, Mutex, OnceLock};

pub(super) struct Accelerator {
    // A Metal session serializes submissions to its shared arena. If the
    // driver fails, retire it before the next worker submits another line.
    session: Mutex<Option<Arc<dyn DeviceSession>>>,
    output: Output,
}

enum Output {
    Map,
    Direction,
    Pairs(usize),
}

impl Output {
    fn valid(&self, input: &[usize], tensor: &Tensor) -> bool {
        if tensor.dtype != DType::F32
            || tensor.shape.iter().any(|&d| d <= 0)
            || tensor
                .shape
                .iter()
                .try_fold(1usize, |n, &d| n.checked_mul(d as usize))
                != Some(tensor.f32.len())
        {
            return false;
        }
        let [batch, _, height, width] = *input else {
            return false;
        };
        match self {
            Self::Direction => {
                tensor.shape == [batch as i64, 2]
                    && tensor.f32.as_chunks::<2>().0.iter().all(|pair| {
                        pair.iter().all(|p| (0.0..=1.0).contains(p))
                            && (pair[0] + pair[1] - 1.).abs() < 0.0001
                    })
            }
            Self::Map => {
                tensor.shape == [1, 1, height as i64, width as i64]
                    && tensor.f32.iter().all(|p| (0.0..=1.0).contains(p))
            }
            Self::Pairs(classes) => {
                matches!(tensor.shape.as_slice(), [n, _, 2] if *n == batch as i64)
                    && tensor.f32.as_chunks::<2>().0.iter().all(|pair| {
                        (0.0..=1.0).contains(&pair[0]) && (pair[1].to_bits() as usize) < *classes
                    })
            }
        }
    }
}

type PreparedBatch = (Vec<(String, Tensor)>, [usize; 4]);

impl Accelerator {
    pub(super) fn load(graph: &Graph, name: &str) -> Option<Self> {
        if std::env::var("MARKITAI_OCR_DEVICE").as_deref() == Ok("cpu") {
            return None;
        }
        let mut options = SessionOptions::default();
        let output = match name {
            DETECTOR => {
                options.model = ModelRole::Det;
                Output::Map
            }
            CLASSIFIER => {
                options.model = ModelRole::Cls;
                Output::Direction
            }
            MULTILINGUAL | KOREAN => {
                options.model = ModelRole::Rec;
                // Dictionary::parse also includes a blank and a final space.
                Output::Pairs(graph.metadata.get("character")?.lines().count() + 2)
            }
            _ => return None,
        };
        static CONTEXT: OnceLock<Option<MetalContext>> = OnceLock::new();
        autoreleasepool(|_| {
            let context = CONTEXT
                .get_or_init(|| MetalContext::open(None).ok())
                .as_ref()?;
            let mut graph = graph.clone();
            match name {
                CLASSIFIER => graph::classifier(&mut graph)?,
                KOREAN => graph::korean(&mut graph)?,
                _ => lower_scalar_gates(&mut graph),
            }
            let weights = std::mem::take(&mut graph.initializers);
            let session = context.create_session(graph, weights, &options).ok()?;
            if session.kind() != DeviceKind::Metal
                || (options.model == ModelRole::Rec && !session.rec_argmax_pairs())
            {
                return None;
            }
            super::super::trace::line(format_args!("{name} using Metal"));
            Some(Self {
                session: Mutex::new(Some(session)),
                output,
            })
        })
    }

    pub(super) fn active(&self) -> bool {
        self.session.lock().is_ok_and(|session| session.is_some())
    }

    /// Each group uses the very same width (including right padding) as the
    /// corresponding single-line read. Extra padding changes attention.
    pub(super) fn read_lines(&self, recognizer: &Recognizer, cuts: &[&Cut]) -> Result<Vec<Line>> {
        let widths = cuts
            .iter()
            .map(|cut| recognize::input_width(&cut.image, recognize::MIN_WIDTH).0);
        let groups = batches(widths);
        // Prepare batch inputs in parallel, then submit to Metal in sorted
        // descending footprint order so the shared arena reaches peak size on
        // the first batch instead of growing and invalidating cached plans.
        let prepared = spread(groups.len(), |j| {
            let (width, indices) = &groups[j];
            Ok(self.prepare_batch(recognizer, cuts, *width, indices))
        })?;
        let predictions: Vec<Option<Prediction>> = prepared
            .into_iter()
            .map(|item| item.and_then(|(input, shape)| self.run(input, &shape)))
            .collect();
        let read = spread(groups.len(), |j| {
            let (width, indices) = &groups[j];
            if let Some(prediction) = predictions[j].as_ref() {
                let steps = prediction.shape[1];
                return indices
                    .iter()
                    .zip(prediction.values.chunks_exact(steps * 2))
                    .map(|(&i, pairs)| {
                        let cut = cuts[i];
                        let reading = recognize::decode_pairs(pairs, &recognizer.dictionary)?;
                        let (_, scaled) = recognize::input_width(&cut.image, recognize::MIN_WIDTH);
                        let reading = recognizer.finish(&cut.image, *width, scaled, steps, reading);
                        Ok((i, finish_cut(recognizer, cut, reading)?))
                    })
                    .collect::<Result<Vec<_>>>();
            }
            indices
                .iter()
                .map(|&i| Ok((i, read_cut(recognizer, cuts[i])?)))
                .collect()
        })?;
        let mut ordered: Vec<_> = read.into_iter().flatten().collect();
        ordered.sort_unstable_by_key(|&(index, _)| index);
        Ok(ordered.into_iter().map(|(_, line)| line).collect())
    }

    fn prepare_batch(
        &self,
        recognizer: &Recognizer,
        cuts: &[&Cut],
        width: u32,
        indices: &[usize],
    ) -> Option<PreparedBatch> {
        let shape = [indices.len(), 3, recognize::HEIGHT as usize, width as usize];
        let data = batch_input(indices.len(), shape[1..].iter().product(), |i, dst| {
            let line = &cuts[indices[i]].image;
            let (_, scaled) = recognize::input_width(line, recognize::MIN_WIDTH);
            let pixels = super::resize(line, scaled, recognize::HEIGHT);
            super::write_planes(dst, &pixels, width, 0);
        });
        let input = super::model_input(&recognizer.plan, &shape, data, recognizer.name).ok()?;
        Some((input, shape))
    }

    pub(super) fn run(&self, input: Vec<(String, Tensor)>, shape: &[usize]) -> Option<Prediction> {
        let mut session = self.session.lock().ok()?;
        let device = session.as_ref()?;
        let result = autoreleasepool(|_| device.run(input));
        if let Ok(outputs) = result
            && let Some(tensor) = outputs.into_iter().next()
            && self.output.valid(shape, &tensor)
        {
            // Rounding at the rotation threshold should not decide the
            // orientation of a whole line. Retry just this batch on CPU.
            if matches!(self.output, Output::Direction)
                && tensor
                    .f32
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .any(|pair| (pair[1] - super::classify::SURE).abs() < 0.0001)
            {
                return None;
            }
            return Some(Prediction {
                values: tensor.f32,
                shape: tensor.shape.into_iter().map(|d| d as usize).collect(),
                pairs: matches!(self.output, Output::Pairs(_)),
            });
        }
        *session = None;
        super::super::trace::line(format_args!(
            "Metal inference failed validation, retrying on CPU"
        ));
        None
    }
}

/// Write independent inputs into a single padded tensor. Large groups of
/// same-width lines can use idle workers even when there is just one batch.
pub(super) fn batch_input(
    count: usize,
    stride: usize,
    write: impl Fn(usize, &mut [f32]) + Sync,
) -> super::F32Buf {
    let mut data = super::F32Buf::with_zeroed(count * stride);
    if count >= 8
        && let Some(pool) = super::pool()
    {
        use rayon::prelude::*;
        pool.install(|| {
            data.par_chunks_exact_mut(stride)
                .enumerate()
                .for_each(|(i, dst)| {
                    let _serial = super::SerialScope::enter();
                    write(i, dst);
                });
        });
    } else {
        for (i, dst) in data.chunks_exact_mut(stride).enumerate() {
            write(i, dst);
        }
    }
    data
}

/// Bound the work and intermediate buffers per submission so the shared
/// Metal arena stays comfortably within the 384 MiB recognizer plan budget.
const MAX_BATCH_WIDTH: usize = 9600;
const MAX_BATCH_LINES: usize = 32;

fn batches(widths: impl Iterator<Item = u32>) -> Vec<(u32, Vec<usize>)> {
    let mut by_width = std::collections::BTreeMap::<u32, Vec<usize>>::new();
    for (i, w) in widths.enumerate() {
        by_width.entry(w).or_default().push(i);
    }
    let mut groups = Vec::new();
    for (w, indices) in by_width {
        let count = (MAX_BATCH_WIDTH / w as usize).clamp(1, MAX_BATCH_LINES);
        for group in indices.chunks(count) {
            groups.push((w, group.to_vec()));
        }
    }
    // Submit the largest activation footprint first so the shared arena reaches
    // its peak size up front instead of growing and invalidating cached plans.
    groups.sort_unstable_by_key(|(w, ids)| std::cmp::Reverse(*w as usize * ids.len()));
    groups
}

/// The GPU planner's rank-four MulAddScale uses a per-channel scale and
/// residual. The attention query instead has a single scalar and zero bias.
/// Keep x * s + 0 as scalar multiplication, including on very wide lines.
fn lower_scalar_gates(graph: &mut Graph) {
    for node in &mut graph.nodes {
        if node.op_type == "MulAddScale"
            && node.inputs.len() == 3
            && graph
                .initializers
                .get(&node.inputs[1])
                .is_some_and(|t| t.f32.len() == 1)
            && graph
                .initializers
                .get(&node.inputs[2])
                .is_some_and(|t| t.f32.as_slice() == [0.0])
        {
            node.op_type = "Mul".into();
            node.inputs.truncate(2);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use qppocr_core::onnx::Node;
    use qppocr_kernels::buf::F32Buf;

    fn tensor(shape: &[i64], values: &[f32]) -> Tensor {
        Tensor {
            dtype: DType::F32,
            shape: shape.to_vec(),
            f32: F32Buf::from_vec(values),
            ..Default::default()
        }
    }

    #[test]
    fn batching_matches_exact_widths_and_restores_every_index() {
        let widths = [
            320, 384, 320, 4800, 1600, 1600, 384, 320, 320, 320, 320, 320, 320, 320,
        ];
        let groups = batches(widths.into_iter());
        let mut indices = Vec::new();
        for (w, ids) in groups {
            assert!(
                ids.len() <= MAX_BATCH_LINES
                    && (ids.len() == 1 || w as usize * ids.len() <= MAX_BATCH_WIDTH)
            );
            assert!(ids.iter().all(|&i| widths[i] == w));
            indices.extend(ids);
        }
        indices.sort_unstable();
        assert_eq!(indices, (0..widths.len()).collect::<Vec<_>>());
    }

    #[test]
    fn only_scalar_gates_without_a_bias_are_lowered() {
        let mut graph = Graph::default();
        for (key, value) in [
            ("s", tensor(&[1], &[0.25])),
            ("zero", tensor(&[], &[0.0])),
            ("channels", tensor(&[2], &[0.25, 0.5])),
        ] {
            graph.initializers.insert(key.into(), value);
        }
        for (scale, bias) in [
            ("s", "zero"),
            ("channels", "zero"),
            ("s", "s"),
            ("s", "residual"),
        ] {
            graph.nodes.push(Node {
                op_type: "MulAddScale".into(),
                inputs: vec!["query".into(), scale.into(), bias.into()],
                ..Default::default()
            });
        }
        lower_scalar_gates(&mut graph);
        assert_eq!(graph.nodes[0].op_type, "Mul");
        assert_eq!(graph.nodes[0].inputs, ["query", "s"]);
        assert!(
            graph.nodes[1..]
                .iter()
                .all(|n| n.op_type == "MulAddScale" && n.inputs.len() == 3)
        );
    }

    #[test]
    fn only_valid_maps_and_top_classes_reach_the_decoder() {
        let input = [1, 3, 1, 2];
        assert!(Output::Direction.valid(&input, &tensor(&[1, 2], &[0.9, 0.1])));
        assert!(!Output::Direction.valid(&input, &tensor(&[1, 2], &[0.9, 0.9])));
        assert!(!Output::Direction.valid(&input, &tensor(&[1, 2], &[f32::NAN, 0.1])));
        assert!(!Output::Direction.valid(&input, &tensor(&[2, 1], &[0.9, 0.1])));
        let pair = |p, i| tensor(&[1, 1, 2], &[p, f32::from_bits(i)]);
        let output = Output::Pairs(3);
        assert!(output.valid(&input, &pair(0.8, 2)));
        assert!(!output.valid(&input, &pair(0.8, 3)));
        assert!(!output.valid(&input, &pair(f32::NAN, 1)));
        assert!(!output.valid(&input, &pair(-3.4e38, 0)));
        assert!(!output.valid(&input, &tensor(&[1, 2, 2], &[0.1, 0.0])));
        assert!(Output::Map.valid(&input, &tensor(&[1, 1, 1, 2], &[1.0, 0.0])));
        assert!(!Output::Map.valid(&input, &tensor(&[1, 1, 1, 2], &[1.0, f32::INFINITY])));
        assert!(!Output::Map.valid(&input, &tensor(&[1, 1, 2, 1], &[0.0, 0.0])));
    }
}
