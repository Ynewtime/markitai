//! Facts about the elements of one parsed page that several passes ask for.
//!
//! The choice of the content region, the reading of its furniture, footnote
//! recovery and the cleaner each ask the elements of a page whether they are
//! hidden, page chrome or notes, and some ask again for every ancestor of an
//! element. Each fact is computed the first time it is asked about an element
//! and kept, in a table with a cell per node of the page's tree, for the rest
//! of the conversion.

use scraper::{ElementRef, Node};
use std::cell::{Cell, OnceCell};
use std::collections::HashSet;
use std::hash::{Hash, Hasher};

/// What is kept of an element: whether it is hidden ([`super::is_hidden`]),
/// full-page chrome ([`super::article::excluded`]), a note
/// ([`super::article::note`]) or a note's context ([`super::note_context`]).
#[derive(Clone, Copy)]
pub(super) enum Fact {
    Hidden,
    Excluded,
    Note,
    NoteContext,
}

/// A node's position among the nodes of its tree. ego_tree keeps a tree's
/// nodes in one vector and numbers each by its place in it (a `NodeId` is
/// that place plus one), and an id hashes as that number alone, which is all
/// this hasher keeps; any other way of hashing an id fails loudly instead of
/// giving a wrong position.
pub(super) fn position(id: impl Hash) -> usize {
    struct Number(usize);
    impl Hasher for Number {
        fn finish(&self) -> u64 {
            self.0 as u64
        }
        fn write(&mut self, _: &[u8]) {
            unreachable!("a node id hashes as one number");
        }
        fn write_usize(&mut self, number: usize) {
            self.0 = number;
        }
    }
    let mut number = Number(0);
    id.hash(&mut number);
    number.0 - 1
}

/// The facts known about the elements of one tree: two bits per fact and
/// node, whether it is known and whether it holds.
pub(super) struct Facts {
    cells: Vec<Cell<u8>>,
    /// Lazily populated IDs of `role="tabpanel"` elements whose controlling
    /// `role="tab"` has `aria-selected="false"` in a tablist with an active tab.
    inactive_tabpanels: OnceCell<HashSet<String>>,
    /// Lazily computed document-wide presence of any `<a hreflang="...">` link.
    /// Avoids walking every `<div>`/`<section>`/`<ul>` in `language_switcher` on
    /// the vast majority of pages that have zero `hreflang` links.
    has_hreflang: OnceCell<bool>,
    /// Lazily computed word count of `<body>` (or root) for `language_list` portal checks.
    body_words: OnceCell<usize>,
    /// Lazily computed document-wide presence of GitHub's `[data-testid="issue-viewer-container"]`.
    has_github_viewer: OnceCell<bool>,
    /// The tree's address, to check that every element asked about is one of
    /// its own.
    #[cfg(debug_assertions)]
    tree: usize,
}

impl Facts {
    /// No facts yet about the elements of `node`'s tree.
    pub(super) fn new(node: ElementRef<'_>) -> Self {
        let tree = node.tree();
        #[cfg(debug_assertions)]
        for (index, node) in tree.nodes().enumerate() {
            assert_eq!(position(node.id()), index, "node positions");
        }
        Self {
            cells: vec![Cell::new(0); tree.values().len()],
            inactive_tabpanels: OnceCell::new(),
            has_hreflang: OnceCell::new(),
            body_words: OnceCell::new(),
            has_github_viewer: OnceCell::new(),
            #[cfg(debug_assertions)]
            tree: std::ptr::from_ref(tree).addr(),
        }
    }

    /// Whether any `<a>` element in the parsed tree carries a non-empty `hreflang` attribute.
    pub(super) fn has_hreflang(&self, element: ElementRef<'_>) -> bool {
        *self.has_hreflang.get_or_init(|| {
            element.tree().values().any(|node| {
                let Node::Element(el) = node else {
                    return false;
                };
                if el.name() != "a" || el.attrs.is_empty() {
                    return false;
                }
                el.attrs.iter().any(|(key, val)| {
                    key.prefix.is_none()
                        && key.ns.is_empty()
                        && &*key.local == "hreflang"
                        && !val.trim().is_empty()
                })
            })
        })
    }

    /// Cached CJK-aware word count of the page's `<body>` (or `fallback` if none).
    pub(super) fn body_words(&self, element: ElementRef<'_>, fallback: usize) -> usize {
        *self.body_words.get_or_init(|| {
            element
                .ancestors()
                .filter_map(ElementRef::wrap)
                .find(|ancestor| ancestor.value().name() == "body")
                .map_or(fallback, super::count_element_words)
        })
    }

    /// Whether any element in the parsed tree has `data-testid="issue-viewer-container"`.
    pub(super) fn has_github_viewer(&self, element: ElementRef<'_>) -> bool {
        *self.has_github_viewer.get_or_init(|| {
            element.tree().values().any(|node| {
                let Node::Element(el) = node else {
                    return false;
                };
                if el.attrs.is_empty() {
                    return false;
                }
                el.attrs.iter().any(|(key, val)| {
                    key.prefix.is_none()
                        && key.ns.is_empty()
                        && &*key.local == "data-testid"
                        && &**val == "issue-viewer-container"
                })
            })
        })
    }

    /// Whether `id` is referenced by an inactive `[role="tab"][aria-selected="false"][aria-controls]`
    /// on a page that also has an active `[role="tab"][aria-selected="true"]`.
    pub(super) fn is_inactive_tabpanel(&self, element: ElementRef<'_>, id: &str) -> bool {
        let ids = self.inactive_tabpanels.get_or_init(|| {
            let mut has_active = false;
            let mut active = HashSet::new();
            let mut inactive = HashSet::new();
            let Some(root) = ElementRef::wrap(element.tree().root())
                .or_else(|| element.tree().root().children().find_map(ElementRef::wrap))
            else {
                return inactive;
            };
            for node in root.descendants().filter_map(ElementRef::wrap) {
                let value = node.value();
                if value.attrs.is_empty() {
                    continue;
                }
                let mut is_tab = false;
                let mut selected: Option<&str> = None;
                let mut controls: Option<&str> = None;
                for (key, val) in &value.attrs {
                    if key.prefix.is_none() && key.ns.is_empty() {
                        match &*key.local {
                            "role" if val.trim().eq_ignore_ascii_case("tab") => is_tab = true,
                            "aria-selected" => selected = Some(val.trim()),
                            "aria-controls" => controls = Some(val.trim()),
                            _ => {}
                        }
                    }
                }
                if !is_tab {
                    continue;
                }
                if selected.is_some_and(|s| s.eq_ignore_ascii_case("true")) {
                    has_active = true;
                    if let Some(ctrl) = controls.filter(|c| !c.is_empty()) {
                        active.insert(ctrl.to_owned());
                    }
                } else if selected.is_some_and(|s| s.eq_ignore_ascii_case("false"))
                    && let Some(ctrl) = controls.filter(|c| !c.is_empty())
                {
                    inactive.insert(ctrl.to_owned());
                }
            }
            if !has_active {
                inactive.clear();
            } else if !active.is_empty() {
                // Any panel also controlled by an active tab (e.g. mobile/desktop dual tabs)
                // is never treated as inactive.
                inactive.retain(|id| !active.contains(id));
            }
            inactive
        });
        ids.contains(id)
    }

    /// Whether `fact` holds for `element`; `compute` says so the first time.
    pub(super) fn remember(
        &self,
        element: ElementRef<'_>,
        fact: Fact,
        compute: impl FnOnce() -> bool,
    ) -> bool {
        #[cfg(debug_assertions)]
        assert_eq!(
            std::ptr::from_ref(element.tree()).addr(),
            self.tree,
            "an element of another tree"
        );
        let cell = &self.cells[position(element.id())];
        let known = 1 << (2 * fact as u8);
        let holds = known << 1;
        if cell.get() & known != 0 {
            return cell.get() & holds != 0;
        }
        let value = compute();
        // `compute` may have learned other facts about the element meanwhile.
        cell.set(cell.get() | known | if value { holds } else { 0 });
        value
    }

    /// [`super::is_hidden`], kept.
    pub(super) fn hidden(&self, element: ElementRef<'_>) -> bool {
        self.remember(element, Fact::Hidden, || super::is_hidden(element))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use scraper::Html;

    #[test]
    fn inactive_tabpanel_lookup_scales_in_constant_time_and_respects_active_tabs() {
        let mut html = String::from(
            r#"<html><body><button role="tab" aria-selected="true" aria-controls="active-panel">Active</button>
            <button role="tab" aria-selected="false" aria-controls="active-panel">Dual</button>"#,
        );
        for i in 0..4000 {
            html.push_str(&format!(
                r#"<button role="tab" aria-selected="false" aria-controls="t{i}">Tab {i}</button>"#
            ));
        }
        html.push_str("</body></html>");
        let doc = Html::parse_document(&html);
        let root = doc.root_element();
        let facts = Facts::new(root);

        assert!(!facts.is_inactive_tabpanel(root, "active-panel"));
        assert!(facts.is_inactive_tabpanel(root, "t0"));
        assert!(facts.is_inactive_tabpanel(root, "t3999"));
        assert!(!facts.is_inactive_tabpanel(root, "missing"));

        super::super::assert_linear_budget(
            "4000 cached inactive tabpanel lookups",
            std::time::Duration::from_millis(250),
            std::time::Duration::from_secs(3),
            || {
                for i in 0..4000 {
                    let miss = format!("y{i}");
                    assert!(!facts.is_inactive_tabpanel(root, &miss));
                }
            },
        );
    }
}
