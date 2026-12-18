// SPDX-License-Identifier: AGPL-3.0-only
//! Pure split-layout model: a binary tree of splits with ratios. No I/O, no UI types.

pub type PaneId = u32;

/// Split direction. `Horizontal` puts panes side by side, `Vertical` stacks them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dir {
    Horizontal,
    Vertical,
}

/// A rectangle in unit-agnostic floats (the caller supplies the area).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rect {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
}

const MIN_RATIO: f32 = 0.1;

#[derive(Clone, Debug)]
enum Node {
    Leaf(PaneId),
    Split {
        dir: Dir,
        /// Share of the area given to the first child.
        ratio: f32,
        a: Box<Node>,
        b: Box<Node>,
    },
}

impl Node {
    fn contains(&self, id: PaneId) -> bool {
        match self {
            Node::Leaf(i) => *i == id,
            Node::Split { a, b, .. } => a.contains(id) || b.contains(id),
        }
    }

    fn first_leaf(&self) -> PaneId {
        match self {
            Node::Leaf(i) => *i,
            Node::Split { a, .. } => a.first_leaf(),
        }
    }

    fn collect(&self, out: &mut Vec<PaneId>) {
        match self {
            Node::Leaf(i) => out.push(*i),
            Node::Split { a, b, .. } => {
                a.collect(out);
                b.collect(out);
            }
        }
    }

    fn split_leaf(&mut self, target: PaneId, dir: Dir, new: PaneId) -> bool {
        match self {
            Node::Leaf(i) if *i == target => {
                *self = Node::Split {
                    dir,
                    ratio: 0.5,
                    a: Box::new(Node::Leaf(target)),
                    b: Box::new(Node::Leaf(new)),
                };
                true
            }
            Node::Leaf(_) => false,
            Node::Split { a, b, .. } => {
                a.split_leaf(target, dir, new) || b.split_leaf(target, dir, new)
            }
        }
    }

    /// Remove `id`; returns the replacement subtree (None when this node was the leaf itself).
    fn remove(self, id: PaneId) -> Option<Node> {
        match self {
            Node::Leaf(i) if i == id => None,
            leaf @ Node::Leaf(_) => Some(leaf),
            Node::Split { dir, ratio, a, b } => match (a.remove(id), b.remove(id)) {
                (Some(a), Some(b)) => Some(Node::Split {
                    dir,
                    ratio,
                    a: Box::new(a),
                    b: Box::new(b),
                }),
                (one, other) => one.or(other),
            },
        }
    }

    fn resize(&mut self, id: PaneId, delta: f32) -> bool {
        if let Node::Split { ratio, a, b, .. } = self {
            // Prefer the deepest split that holds the pane.
            if a.resize(id, delta) || b.resize(id, delta) {
                return true;
            }
            let sign = if a.contains(id) {
                1.0
            } else if b.contains(id) {
                -1.0
            } else {
                return false;
            };
            *ratio = (*ratio + sign * delta).clamp(MIN_RATIO, 1.0 - MIN_RATIO);
            return true;
        }
        false
    }

    fn layout(&self, r: Rect, out: &mut Vec<(PaneId, Rect)>) {
        match self {
            Node::Leaf(i) => out.push((*i, r)),
            Node::Split { dir, ratio, a, b } => {
                let (ra, rb) = match dir {
                    Dir::Horizontal => {
                        let w = r.w * ratio;
                        (
                            Rect { w, ..r },
                            Rect {
                                x: r.x + w,
                                w: r.w - w,
                                ..r
                            },
                        )
                    }
                    Dir::Vertical => {
                        let h = r.h * ratio;
                        (
                            Rect { h, ..r },
                            Rect {
                                y: r.y + h,
                                h: r.h - h,
                                ..r
                            },
                        )
                    }
                };
                a.layout(ra, out);
                b.layout(rb, out);
            }
        }
    }
}

/// The set of panes and which one has focus.
#[derive(Clone, Debug, Default)]
pub struct PaneSet {
    root: Option<Node>,
    focus: Option<PaneId>,
    next_id: PaneId,
}

impl PaneSet {
    pub fn new() -> Self {
        Self::default()
    }

    /// Add a pane by splitting the focused one (or as the root when empty); it takes focus.
    pub fn add(&mut self, dir: Dir) -> PaneId {
        let id = self.next_id;
        self.next_id += 1;
        match (&mut self.root, self.focus) {
            (Some(root), Some(f)) => {
                if !root.split_leaf(f, dir, id) {
                    root.split_leaf(root.first_leaf(), dir, id);
                }
            }
            _ => self.root = Some(Node::Leaf(id)),
        }
        self.focus = Some(id);
        id
    }

    /// Close a pane; its sibling takes the space. Returns false for an unknown id.
    pub fn close(&mut self, id: PaneId) -> bool {
        if !self.ids().contains(&id) {
            return false;
        }
        self.root = self.root.take().and_then(|r| r.remove(id));
        if self.focus == Some(id) {
            self.focus = self.root.as_ref().map(Node::first_leaf);
        }
        true
    }

    pub fn focused(&self) -> Option<PaneId> {
        self.focus
    }

    /// Focus a pane; returns false for an unknown id.
    pub fn focus(&mut self, id: PaneId) -> bool {
        let known = self.ids().contains(&id);
        if known {
            self.focus = Some(id);
        }
        known
    }

    /// Move focus to the next pane in layout order, wrapping around.
    pub fn focus_next(&mut self) {
        let ids = self.ids();
        if let Some(pos) = ids.iter().position(|i| Some(*i) == self.focus) {
            self.focus = ids.get((pos + 1) % ids.len()).copied();
        }
    }

    /// Grow (positive) or shrink (negative) a pane by `delta` of its parent split.
    pub fn resize(&mut self, id: PaneId, delta: f32) -> bool {
        self.root.as_mut().is_some_and(|r| r.resize(id, delta))
    }

    /// Pane ids in layout order.
    pub fn ids(&self) -> Vec<PaneId> {
        let mut v = Vec::new();
        if let Some(r) = &self.root {
            r.collect(&mut v);
        }
        v
    }

    /// Place every pane inside `area`.
    pub fn rects(&self, area: Rect) -> Vec<(PaneId, Rect)> {
        let mut v = Vec::new();
        if let Some(r) = &self.root {
            r.layout(area, &mut v);
        }
        v
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const AREA: Rect = Rect {
        x: 0.0,
        y: 0.0,
        w: 100.0,
        h: 50.0,
    };

    #[test]
    fn add_splits_focused_pane() {
        let mut s = PaneSet::new();
        let a = s.add(Dir::Horizontal);
        let b = s.add(Dir::Vertical);
        assert_eq!(s.focused(), Some(b));
        let r = s.rects(AREA);
        assert_eq!(r.len(), 2);
        assert_eq!(
            r[0],
            (
                a,
                Rect {
                    x: 0.0,
                    y: 0.0,
                    w: 100.0,
                    h: 25.0
                }
            )
        );
        assert_eq!(
            r[1],
            (
                b,
                Rect {
                    x: 0.0,
                    y: 25.0,
                    w: 100.0,
                    h: 25.0
                }
            )
        );
    }

    #[test]
    fn close_gives_space_to_sibling_and_moves_focus() {
        let mut s = PaneSet::new();
        let a = s.add(Dir::Horizontal);
        let b = s.add(Dir::Horizontal);
        assert!(s.close(b));
        assert_eq!(s.focused(), Some(a));
        assert_eq!(s.rects(AREA), vec![(a, AREA)]);
        assert!(!s.close(b));
        assert!(s.close(a));
        assert_eq!(s.focused(), None);
        assert!(s.rects(AREA).is_empty());
    }

    #[test]
    fn focus_and_wrap() {
        let mut s = PaneSet::new();
        let a = s.add(Dir::Horizontal);
        let b = s.add(Dir::Horizontal);
        assert!(s.focus(a));
        s.focus_next();
        assert_eq!(s.focused(), Some(b));
        s.focus_next();
        assert_eq!(s.focused(), Some(a));
        assert!(!s.focus(99));
    }

    #[test]
    fn resize_moves_divider_and_clamps() {
        let mut s = PaneSet::new();
        let a = s.add(Dir::Horizontal);
        let b = s.add(Dir::Horizontal);
        assert!(s.resize(a, 0.2));
        let r = s.rects(AREA);
        assert!((r[0].1.w - 70.0).abs() < 1e-3);
        // Growing b shrinks a.
        assert!(s.resize(b, 0.2));
        assert!((s.rects(AREA)[0].1.w - 50.0).abs() < 1e-3);
        assert!(s.resize(a, 5.0));
        assert!((s.rects(AREA)[0].1.w - 90.0).abs() < 1e-3);
        assert!(!s.resize(42, 0.1));
    }

    #[test]
    fn nested_close_keeps_other_split() {
        let mut s = PaneSet::new();
        let a = s.add(Dir::Horizontal);
        let b = s.add(Dir::Vertical);
        let c = s.add(Dir::Vertical);
        assert!(s.close(b));
        assert_eq!(s.ids(), vec![a, c]);
    }
}
