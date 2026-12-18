//! markitai: stable outline signatures shared with the offline index builder.
//! No font instructions, bitmaps, outlines or names are stored in the index.

use ttf_parser::OutlineBuilder;

// The 21 low bits of an index word hold one Unicode scalar. Only the
// remaining bits identify a drawing. Ambiguous keys are omitted.
pub(super) const SCALAR_MASK: u64 = (1 << 21) - 1;

pub(super) struct Shape {
    signature: u64,
    commands: usize,
}

impl Shape {
    pub(super) fn new(slot: u16) -> Self {
        // FNV-style mixing over the slot and drawing operations in font units.
        let mut shape = Self {
            signature: 0xcbf29ce484222325,
            commands: 0,
        };
        shape.add(u32::from(slot));
        shape
    }

    fn add(&mut self, n: u32) {
        self.signature = (self.signature ^ u64::from(n)).wrapping_mul(0x100000001b3);
    }

    fn op(&mut self, tag: u32, coords: &[f32]) {
        self.commands += 1;
        self.add(tag);
        for coord in coords {
            self.add(coord.to_bits());
        }
    }

    pub(super) fn finish(&self) -> Option<u64> {
        (self.commands >= 3).then_some(self.signature & !SCALAR_MASK)
    }
}

impl OutlineBuilder for Shape {
    fn move_to(&mut self, x: f32, y: f32) {
        self.op(1, &[x, y]);
    }
    fn line_to(&mut self, x: f32, y: f32) {
        self.op(2, &[x, y]);
    }
    fn quad_to(&mut self, x1: f32, y1: f32, x: f32, y: f32) {
        self.op(3, &[x1, y1, x, y]);
    }
    fn curve_to(&mut self, x1: f32, y1: f32, x2: f32, y2: f32, x: f32, y: f32) {
        self.op(4, &[x1, y1, x2, y2, x, y]);
    }
    fn close(&mut self) {
        self.op(5, &[]);
    }
}
