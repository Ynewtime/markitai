//! Adapt the verified classifier and Korean recognizer for the Metal
//! planner. Only the device copy of the graph is modified. An unexpected
//! representation leaves that model on its original CPU session.

use super::{DType, Graph, Tensor};
use qppocr_core::onnx::{Attribute, Node};
use qppocr_kernels::buf::F32Buf;

fn scalar(t: &Tensor) -> Option<f32> {
    match t.f32.as_slice() {
        [f] if t.dtype == DType::F32 && f.is_finite() => Some(*f),
        _ => None,
    }
}

/// The Metal planner expects Clip bounds as attributes and supports
/// scalar multiplication. The classifier exports Clip with two constant
/// inputs and its hard-swish ends with division by a scalar.
pub(super) fn classifier(graph: &mut Graph) -> Option<()> {
    fold_bias(graph);
    for (i, node) in graph.nodes.iter_mut().enumerate() {
        match node.op_type.as_str() {
            "Clip" if node.inputs.len() == 3 => {
                for (input, key) in node.inputs[1..].iter().zip(["min", "max"]) {
                    if node.attr(key).is_some() {
                        return None;
                    }
                    node.attrs.push(Attribute {
                        name: key.to_owned(),
                        f: scalar(graph.initializers.get(input)?)?,
                        has_f: true,
                        ..Default::default()
                    });
                }
                node.inputs.truncate(1);
            }
            "Div" if node.inputs.len() == 2 => {
                let divisor = graph.initializers.get(&node.inputs[1])?;
                let reciprocal = scalar(divisor)?.recip();
                if !reciprocal.is_finite() {
                    return None;
                }
                let name = format!("{}__reciprocal_{i}", node.name);
                let mut factor = divisor.clone();
                factor.f32 = F32Buf::from_vec(&[reciprocal]);
                factor.name = name.clone();
                if graph.initializers.insert(name.clone(), factor).is_some() {
                    return None;
                }
                node.op_type = "Mul".into();
                node.inputs[1] = name;
            }
            _ => (),
        }
    }
    Some(())
}

/// Conv(x, w) + reshape(b, [1,C,1,1]) is Conv(x, w, b). Leave shared
/// results, residuals, other broadcast axes and activated convolutions
/// alone. This avoids treating an unbatched bias as a batch of gates.
fn fold_bias(graph: &mut Graph) {
    let mut uses = std::collections::HashMap::<&str, usize>::new();
    for name in graph
        .nodes
        .iter()
        .flat_map(|n| &n.inputs)
        .chain(&graph.outputs)
    {
        *uses.entry(name).or_default() += 1;
    }
    let mut folds = Vec::new();
    for (i, nodes) in graph.nodes.windows(3).enumerate() {
        let [conv, reshape, add] = nodes else {
            continue;
        };
        if conv.op_type != "Conv"
            || reshape.op_type != "Reshape"
            || add.op_type != "Add"
            || conv.attr("act").is_some()
            || conv.inputs.len() != 2
            || reshape.inputs.len() != 2
            || conv.outputs.len() != 1
            || reshape.outputs.len() != 1
            || add.outputs.len() != 1
            || add.inputs.len() != 2
            || add.inputs[0] != conv.outputs[0]
            || add.inputs[1] != reshape.outputs[0]
            || add.inputs.iter().any(|n| uses.get(n.as_str()) != Some(&1))
        {
            continue;
        }
        let lookup = |name: &String| graph.initializers.get(name);
        if let (Some(weight), Some(bias), Some(shape)) = (
            lookup(&conv.inputs[1]),
            lookup(&reshape.inputs[0]),
            lookup(&reshape.inputs[1]),
        ) && let [channels, _, _, _] = weight.shape[..]
            && shape.i64 == [1, channels, 1, 1]
            && bias.shape == [channels]
        {
            folds.push(i);
        }
    }
    let mut skip = vec![false; graph.nodes.len()];
    for i in folds {
        let bias = graph.nodes[i + 1].inputs[0].clone();
        graph.nodes[i].inputs.push(bias);
        graph.nodes[i].outputs = graph.nodes[i + 2].outputs.clone();
        skip[i + 1..=i + 2].fill(true);
    }
    let mut skip = skip.into_iter();
    graph.nodes.retain(|_| !skip.next().unwrap_or_default());
    graph.node_count = graph.nodes.len() as i64;
}

/// Affine gates in this recognizer are scalar. A rank-four MulAddScale
/// in the planner would interpret the factors as per-channel vectors.
pub(super) fn korean(graph: &mut Graph) -> Option<()> {
    korean_view(graph)?;
    let mut nodes = Vec::with_capacity(graph.nodes.len());
    for (i, mut node) in std::mem::take(&mut graph.nodes).into_iter().enumerate() {
        if node.op_type == "MulAddScale"
            && node.inputs.len() == 3
            && graph
                .initializers
                .get(&node.inputs[1])
                .and_then(scalar)
                .is_some()
        {
            scalar(graph.initializers.get(&node.inputs[2])?)?;
            let mid = format!("{}__scale_{i}", node.outputs.first()?);
            nodes.push(Node {
                op_type: "Mul".into(),
                name: mid.clone(),
                inputs: node.inputs[..2].to_vec(),
                outputs: vec![mid.clone()],
                ..Default::default()
            });
            node.op_type = "Add".into();
            node.inputs = vec![mid, node.inputs[2].clone()];
        }
        nodes.push(node);
    }
    graph.node_count = nodes.len() as i64;
    graph.nodes = nodes;
    Some(())
}

/// In the verified Korean PP-OCRv5 head, the sequence [N,T,C] becomes
/// [N,1,T,C] then [N,C,1,T] for a 1x1 convolution. The Metal convolution
/// already expects channels last in memory. Keep the logical dimensions
/// but use a view so the planner does not also transpose the storage.
fn korean_view(graph: &mut Graph) -> Option<()> {
    let mut bridges = graph.nodes.windows(3).enumerate().filter(|(_, w)| {
        w[0].op_type == "Reshape"
            && w[1].op_type == "Transpose"
            && w[2].op_type == "Conv"
            && w[1].attr("perm").is_some_and(|a| a.ints == [0, 3, 1, 2])
    });
    let (i, [reshape, transpose, conv]) = bridges.next()? else {
        return None;
    };
    if bridges.next().is_some()
        || transpose.inputs.len() != 1
        || reshape.outputs != transpose.inputs
        || transpose.outputs.len() != 1
        || transpose.outputs.first() != conv.inputs.first()
        || conv.attr("group").is_some_and(|a| a.i != 1)
        || graph.outputs.contains(&transpose.outputs[0])
        || graph
            .nodes
            .iter()
            .flat_map(|n| &n.inputs)
            .filter(|input| *input == &transpose.outputs[0])
            .count()
            != 1
    {
        return None;
    }
    let weight = graph.initializers.get(conv.inputs.get(1)?)?;
    let [_, channels, 1, 1] = weight.shape[..] else {
        return None;
    };
    if channels <= 0 || channels % 4 != 0 {
        return None;
    }
    let name = format!("{}__view_{i}", transpose.name);
    let shape = Tensor {
        name: name.clone(),
        dtype: DType::I64,
        shape: vec![4],
        i64: vec![0, channels, 1, -1],
        ..Default::default()
    };
    if graph.initializers.insert(name.clone(), shape).is_some() {
        return None;
    }
    let view = &mut graph.nodes[i + 1];
    view.op_type = "Reshape".into();
    view.attrs.clear();
    view.inputs.push(name);
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn node(op: &str, inputs: &[&str], output: &str) -> Node {
        Node {
            op_type: op.into(),
            inputs: inputs.iter().map(|s| s.to_string()).collect(),
            outputs: vec![output.into()],
            ..Default::default()
        }
    }

    fn constant(value: f32) -> Tensor {
        Tensor {
            dtype: DType::F32,
            f32: F32Buf::from_vec(&[value]),
            ..Default::default()
        }
    }

    #[test]
    fn classifier_keeps_clip_bounds_and_divisor_for_other_users() {
        let mut graph = Graph::default();
        graph.initializers.insert("low".into(), constant(0.));
        graph.initializers.insert("high".into(), constant(6.));
        graph.nodes.push(node("Clip", &["x", "low", "high"], "a"));
        graph.nodes.push(node("Div", &["a", "high"], "y"));
        for bad in [0., f32::NAN, f32::INFINITY, f32::from_bits(1)] {
            let mut invalid = graph.clone();
            invalid.initializers.insert("high".into(), constant(bad));
            assert_eq!(classifier(&mut invalid), None);
        }
        classifier(&mut graph).unwrap();
        assert_eq!(graph.nodes[0].inputs, ["x"]);
        assert_eq!(graph.nodes[0].attr("min").unwrap().f, 0.);
        assert_eq!(graph.nodes[0].attr("max").unwrap().f, 6.);
        let mul = &graph.nodes[1];
        assert_eq!(mul.op_type, "Mul");
        assert_eq!(scalar(&graph.initializers[&mul.inputs[1]]), Some(1. / 6.));
        assert_eq!(scalar(&graph.initializers["high"]), Some(6.));
    }

    #[test]
    fn only_private_unactivated_channel_biases_fold() {
        let mut graph = Graph::default();
        graph.initializers.entry("w".into()).or_default().shape = vec![4, 16, 1, 1];
        graph.initializers.entry("b".into()).or_default().shape = vec![4];
        graph.initializers.entry("shape".into()).or_default().i64 = vec![1, 4, 1, 1];
        graph.nodes.push(node("Conv", &["x", "w"], "a"));
        graph.nodes.push(node("Reshape", &["b", "shape"], "c"));
        graph.nodes.push(node("Add", &["a", "c"], "y"));
        let mut shared = graph.clone();
        shared.outputs.push("a".into());
        let mut other_axis = graph.clone();
        other_axis.initializers.get_mut("shape").unwrap().i64 = vec![1, 1, 1, 4];
        let mut activated = graph.clone();
        activated.nodes[0].attrs.push(Attribute {
            name: "act".into(),
            ..Default::default()
        });
        for mut variant in [shared, other_axis, activated] {
            fold_bias(&mut variant);
            assert_eq!(variant.nodes.len(), 3);
        }
        fold_bias(&mut graph);
        assert_eq!(graph.nodes.len(), 1);
        assert_eq!(graph.node_count, 1);
        assert_eq!(graph.nodes[0].inputs, ["x", "w", "b"]);
        assert_eq!(graph.nodes[0].outputs, ["y"]);
    }

    #[test]
    fn korean_view_is_private_to_the_verified_convolution_layout() {
        let mut graph = Graph::default();
        graph.initializers.entry("w".into()).or_default().shape = vec![4, 16, 1, 1];
        graph.initializers.insert("s".into(), constant(0.5));
        graph.initializers.insert("b".into(), constant(0.125));
        graph.nodes.push(node("Reshape", &["x", "shape"], "a"));
        graph.nodes.push(node("Transpose", &["a"], "t"));
        graph.nodes[1].attrs.push(Attribute {
            name: "perm".into(),
            ints: vec![0, 3, 1, 2],
            ..Default::default()
        });
        graph.nodes.push(node("Conv", &["t", "w"], "c"));
        graph.nodes.push(node("MulAddScale", &["c", "s", "b"], "y"));
        let mut shared = graph.clone();
        shared.nodes.push(node("Identity", &["t"], "out"));
        let mut wrong_perm = graph.clone();
        wrong_perm.nodes[1].attrs[0].ints.swap(2, 3);
        let mut other_weight = graph.clone();
        other_weight.initializers.get_mut("w").unwrap().shape = vec![4, 16, 3, 3];
        for mut variant in [shared, wrong_perm, other_weight] {
            assert_eq!(korean(&mut variant), None);
        }
        korean(&mut graph).unwrap();
        let view = &graph.nodes[1];
        assert_eq!(view.op_type, "Reshape");
        assert!(view.attrs.is_empty());
        assert_eq!(graph.initializers[&view.inputs[1]].i64, [0, 16, 1, -1]);
        assert_eq!(graph.node_count, 5);
        assert_eq!(graph.nodes[3].op_type, "Mul");
        assert_eq!(graph.nodes[4].op_type, "Add");
        assert_eq!(graph.nodes[4].inputs[0], graph.nodes[3].outputs[0]);
        assert_eq!(graph.nodes[4].inputs[1], "b");
        assert_eq!(graph.nodes[4].outputs, ["y"]);
    }
}
