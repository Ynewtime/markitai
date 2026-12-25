//! Namespace-aware DOM built on quick-xml.
//!
//! Parses from bytes so BOMs and encoding declarations are honored. Element
//! and attribute names carry their resolved namespace URI (interned). Depth
//! and node caps are enforced during parsing; recoverable malformations
//! (unclosed or mismatched tags) are repaired deliberately and logged, never
//! silently.

use crate::error::ConvertError;
use crate::package::limits;
use quick_xml::Reader;
use quick_xml::events::{BytesStart, Event};
use quick_xml::name::{NamespaceResolver, QName, ResolveResult};
use std::collections::HashMap;
use std::collections::hash_map::RandomState;
use std::hash::{BuildHasher, Hasher};
use std::rc::Rc;

/// markitai: Per-map randomized non-cryptographic 64-bit mixer (128-bit folded
/// multiply) for internal XML/grid lookup tables. Randomizing `(seed, secret)`
/// per map from `std::collections::hash_map::RandomState` prevents offline
/// O(N^2) HashDoS on attacker-controlled `(r, c)` coordinates or XML URIs.
#[derive(Clone)]
pub(crate) struct FastBuildHasher {
    seed: u64,
    secret: u64,
}

impl Default for FastBuildHasher {
    #[inline]
    fn default() -> Self {
        let state = RandomState::new();
        let seed = state.hash_one(0x9e37_79b9_7f4a_7c15u64);
        let secret = state.hash_one(0xbf58_476d_1ce4_e5b9u64) | 1;
        Self { seed, secret }
    }
}

impl BuildHasher for FastBuildHasher {
    type Hasher = FastHasher;

    #[inline]
    fn build_hasher(&self) -> Self::Hasher {
        FastHasher { state: self.seed, secret: self.secret }
    }
}

pub(crate) struct FastHasher {
    state: u64,
    secret: u64,
}

#[inline]
fn folded_mul(a: u64, b: u64) -> u64 {
    let full = u128::from(a).wrapping_mul(u128::from(b));
    (full as u64) ^ ((full >> 64) as u64)
}

impl Hasher for FastHasher {
    #[inline]
    fn finish(&self) -> u64 {
        folded_mul(self.state, self.secret)
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut h = folded_mul(self.state ^ (bytes.len() as u64), self.secret);
        let mut chunks = bytes.chunks_exact(8);
        for chunk in chunks.by_ref() {
            let word = u64::from_ne_bytes(chunk.try_into().unwrap());
            h = folded_mul(h ^ word, self.secret);
        }
        let rem = chunks.remainder();
        if !rem.is_empty() {
            let mut tail = 0u64;
            for (i, &b) in rem.iter().enumerate() {
                tail |= u64::from(b) << (i * 8);
            }
            h = folded_mul(h ^ tail, self.secret);
        }
        self.state = h;
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.state = folded_mul(self.state ^ u64::from(i), self.secret);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.state = folded_mul(self.state ^ (i as u64), self.secret);
    }
}

pub(crate) type FastMap<K, V> = HashMap<K, V, FastBuildHasher>;
pub(crate) type FastSet<T> = std::collections::HashSet<T, FastBuildHasher>;

/// Well-known namespace URIs.
pub mod ns {
    pub const W: &str = "http://schemas.openxmlformats.org/wordprocessingml/2006/main";
    pub const R: &str = "http://schemas.openxmlformats.org/officeDocument/2006/relationships";
    pub const A: &str = "http://schemas.openxmlformats.org/drawingml/2006/main";
    pub const PIC: &str = "http://schemas.openxmlformats.org/drawingml/2006/picture";
    pub const WP: &str = "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing";
    pub const MC: &str = "http://schemas.openxmlformats.org/markup-compatibility/2006";
    pub const CHART: &str = "http://schemas.openxmlformats.org/drawingml/2006/chart";
    pub const DGM: &str = "http://schemas.openxmlformats.org/drawingml/2006/diagram";
    pub const P: &str = "http://schemas.openxmlformats.org/presentationml/2006/main";
    pub const SML: &str = "http://schemas.openxmlformats.org/spreadsheetml/2006/main";
    pub const PKG_RELS: &str = "http://schemas.openxmlformats.org/package/2006/relationships";

    pub const OFFICE: &str = "urn:oasis:names:tc:opendocument:xmlns:office:1.0";
    pub const TEXT: &str = "urn:oasis:names:tc:opendocument:xmlns:text:1.0";
    pub const TABLE: &str = "urn:oasis:names:tc:opendocument:xmlns:table:1.0";
    pub const DRAW: &str = "urn:oasis:names:tc:opendocument:xmlns:drawing:1.0";
    pub const STYLE: &str = "urn:oasis:names:tc:opendocument:xmlns:style:1.0";
    pub const FO: &str = "urn:oasis:names:tc:opendocument:xmlns:xsl-fo-compatible:1.0";
    pub const PRESENTATION: &str = "urn:oasis:names:tc:opendocument:xmlns:presentation:1.0";
    pub const MANIFEST: &str = "urn:oasis:names:tc:opendocument:xmlns:manifest:1.0";
    pub const XLINK: &str = "http://www.w3.org/1999/xlink";
    pub const XML: &str = "http://www.w3.org/XML/1998/namespace";
    pub const SVG_COMPAT: &str = "urn:oasis:names:tc:opendocument:xmlns:svg-compatible:1.0";
    pub const FORM: &str = "urn:oasis:names:tc:opendocument:xmlns:form:1.0";
    /// markitai: ODF chart documents (`chart:chart`).
    pub const ODF_CHART: &str = "urn:oasis:names:tc:opendocument:xmlns:chart:1.0";

    pub const VML: &str = "urn:schemas-microsoft-com:vml";
    pub const O_VML: &str = "urn:schemas-microsoft-com:office:office";
    pub const X_VML: &str = "urn:schemas-microsoft-com:office:excel";
    pub const WPS: &str = "http://schemas.microsoft.com/office/word/2010/wordprocessingShape";
    pub const WPG: &str = "http://schemas.microsoft.com/office/word/2010/wordprocessingGroup";
    pub const W14: &str = "http://schemas.microsoft.com/office/word/2010/wordml";
    pub const A14: &str = "http://schemas.microsoft.com/office/drawing/2010/main";

    pub const M: &str = "http://schemas.openxmlformats.org/officeDocument/2006/math";
    pub const MATHML: &str = "http://www.w3.org/1998/Math/MathML";
}

// markitai: share short local names in one part. An element still
// owns its namespace binding independently of this spelling.
#[derive(Clone, Debug, Default)]
pub struct Local(Rc<str>);

impl Local {
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl std::ops::Deref for Local {
    type Target = str;
    fn deref(&self) -> &str {
        self.as_str()
    }
}

impl PartialEq<&str> for Local {
    fn eq(&self, value: &&str) -> bool {
        self.as_str() == *value
    }
}

impl std::fmt::Display for Local {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl From<&str> for Local {
    fn from(value: &str) -> Self {
        Self(Rc::from(value))
    }
}

#[derive(Debug)]
pub enum Node {
    Elem(Element),
    Text(String),
}

#[derive(Debug)]
pub struct Element {
    /// Resolved namespace URI (interned); `None` for unqualified names.
    pub ns: Option<Rc<str>>,
    pub local: Local,
    pub attrs: Rc<Vec<Attr>>,
    pub children: Vec<Node>,
}

#[derive(Debug)]
pub struct Attr {
    pub ns: Option<Rc<str>>,
    pub local: Local,
    pub value: String,
}

impl Element {
    fn empty_copy(&self) -> Self {
        Self {
            ns: self.ns.clone(),
            local: self.local.clone(),
            attrs: self.attrs.clone(),
            children: Vec::new(),
        }
    }

    pub fn is(&self, ns: &str, local: &str) -> bool {
        self.local == local && self.ns.as_deref() == Some(ns)
    }

    /// Same-vocabulary attribute lookup: the qualified attribute wins, and
    /// an explicitly unqualified one with the same local name is accepted
    /// as a deliberate leniency - schemas often leave their own attributes
    /// unqualified (DrawingML `gridSpan`) and producers vary. Lookups in a
    /// *different* vocabulary than the element's (`r:id`, `xml:id`) must use
    /// [`Element::attr_qualified`], where that fallback would misattribute.
    pub fn attr(&self, ns: &str, local: &str) -> Option<&str> {
        self.attr_qualified(ns, local).or_else(|| self.attr_unqualified(local))
    }

    /// Strictly namespace-qualified attribute lookup, no fallback.
    pub fn attr_qualified(&self, ns: &str, local: &str) -> Option<&str> {
        self.attrs
            .iter()
            .find(|a| a.local == local && matches!(&a.ns, Some(n) if **n == *ns))
            .map(|a| a.value.as_str())
    }

    /// Explicitly unqualified attribute lookup (no namespace), no fallback.
    pub fn attr_unqualified(&self, local: &str) -> Option<&str> {
        self.attrs.iter().find(|a| a.local == local && a.ns.is_none()).map(|a| a.value.as_str())
    }

    /// Attribute by local name regardless of namespace. For elements whose
    /// vocabulary is unambiguous in context (relationships, container files).
    pub fn attr_any(&self, local: &str) -> Option<&str> {
        self.attrs.iter().find(|a| a.local == local).map(|a| a.value.as_str())
    }

    pub fn child_elems(&self) -> impl Iterator<Item = &Element> {
        self.children.iter().filter_map(|n| match n {
            Node::Elem(e) => Some(e),
            Node::Text(_) => None,
        })
    }

    pub fn find(&self, ns: &str, local: &str) -> Option<&Element> {
        self.child_elems().find(|e| e.is(ns, local))
    }

    pub fn find_all<'a>(
        &'a self,
        ns: &'a str,
        local: &'a str,
    ) -> impl Iterator<Item = &'a Element> {
        self.child_elems().filter(move |e| e.is(ns, local))
    }

    /// All descendant nodes (elements and text), depth-first in document
    /// order, iteratively (deep DOMs must not overflow the call stack).
    pub fn descendant_nodes(&self) -> DescendantNodes<'_> {
        let mut stack: Vec<&Node> = self.children.iter().collect();
        stack.reverse();
        DescendantNodes { stack }
    }

    /// All descendant elements, depth-first in document order, lazily.
    pub fn descendant_elems(&self) -> impl Iterator<Item = &Element> {
        self.descendant_nodes().filter_map(|node| match node {
            Node::Elem(e) => Some(e),
            Node::Text(_) => None,
        })
    }

    /// First descendant with the given name, depth-first.
    pub fn first_descendant(&self, ns: &str, local: &str) -> Option<&Element> {
        self.descendant_elems().find(|e| e.is(ns, local))
    }

    /// All descendants with the given name, in document order, lazily.
    pub fn descendants<'a>(
        &'a self,
        ns: &'a str,
        local: &'a str,
    ) -> impl Iterator<Item = &'a Element> {
        self.descendant_elems().filter(move |e| e.is(ns, local))
    }

    /// All descendants matching a local name regardless of namespace, in
    /// document order. For vocabularies where the namespace varies across
    /// producers (EPUB container/OPF metadata).
    pub fn descendants_any<'a>(&'a self, local: &'a str) -> impl Iterator<Item = &'a Element> {
        self.descendant_elems().filter(move |e| e.local == local)
    }

    /// Concatenated text of all descendant text nodes.
    pub fn text(&self) -> String {
        let mut out = String::new();
        for node in self.descendant_nodes() {
            if let Node::Text(t) = node {
                out.push_str(t);
            }
        }
        out
    }
}

/// Iterative depth-first traversal over a subtree's nodes; the shared core
/// of every descendant lookup.
pub struct DescendantNodes<'a> {
    stack: Vec<&'a Node>,
}

impl<'a> Iterator for DescendantNodes<'a> {
    type Item = &'a Node;

    fn next(&mut self) -> Option<&'a Node> {
        let node = self.stack.pop()?;
        if let Node::Elem(e) = node {
            let start = self.stack.len();
            self.stack.extend(e.children.iter());
            self.stack[start..].reverse();
        }
        Some(node)
    }
}

/// Parse an XML part into a synthetic root element containing the top-level
/// nodes. Encoding comes from the BOM or XML declaration; the part is
/// transcoded to UTF-8 before parsing so namespace resolution sees one
/// consistent encoding.
pub fn parse_xml(bytes: &[u8]) -> Result<Element, ConvertError> {
    parse_xml_with(bytes, None, &mut |_| {})
}

/// markitai: [`parse_xml`], handing each closed `child` element of a `parent`
/// element (both by local name) to `detached` instead of keeping it in the
/// tree, so a part made of many such records (a worksheet's `sheetData/row`)
/// is read one record at a time. The node budget still counts every node.
pub fn parse_xml_with(
    bytes: &[u8],
    detach: Option<(&str, &str)>,
    detached: &mut dyn FnMut(Element),
) -> Result<Element, ConvertError> {
    let utf8 = to_utf8(bytes);
    let mut reader = Reader::from_reader(utf8.as_ref());
    reader.config_mut().check_end_names = false;

    let mut names = Names::new();
    let mut root = Element {
        ns: None,
        local: Local::default(),
        attrs: names.empty.clone(),
        children: Vec::new(),
    };
    let mut stack: Vec<Element> = Vec::new();
    let mut nodes: usize = 0;
    let mut recovered = false;

    loop {
        let event = reader
            .read_event()
            .map_err(|e| ConvertError::malformed(format!("unparseable xml: {e}")))?;
        match event {
            Event::Start(e) => {
                if stack.len() >= limits::MAX_XML_DEPTH {
                    return Err(ConvertError::ResourceLimit {
                        limit: "max_xml_depth",
                        detail: format!("element nesting exceeds {}", limits::MAX_XML_DEPTH),
                    });
                }
                bump_nodes(&mut nodes)?;
                stack.push(names.start(&e, stack.len())?);
            }
            Event::Empty(e) => {
                bump_nodes(&mut nodes)?;
                let elem = names.start(&e, stack.len())?;
                names.close(stack.len());
                if detaches(detach, &stack, &elem) {
                    detached(elem);
                } else {
                    attach(&mut stack, &mut root, Node::Elem(elem));
                }
            }
            Event::End(end) => match stack.pop() {
                Some(mut elem) => {
                    names.close(stack.len());
                    if elem.local != end.local_name().into_inner() {
                        recovered = true;
                    }
                    elem.children = fitted(elem.children);
                    if detaches(detach, &stack, &elem) {
                        detached(elem);
                    } else {
                        attach(&mut stack, &mut root, Node::Elem(elem));
                    }
                }
                None => recovered = true,
            },
            Event::Text(e) => {
                let text = e.into_inner().into_owned();
                if !text.is_empty() {
                    bump_nodes(&mut nodes)?;
                    push_text(&mut stack, &mut root, text);
                }
            }
            Event::GeneralRef(e) => {
                let name = e.into_inner().into_owned();
                let resolved = resolve_entity(&name).unwrap_or_else(|| format!("&{name};"));
                bump_nodes(&mut nodes)?;
                push_text(&mut stack, &mut root, resolved);
            }
            Event::CData(e) => {
                let text = e.into_inner().into_owned();
                bump_nodes(&mut nodes)?;
                push_text(&mut stack, &mut root, text);
            }
            Event::Eof => break,
            _ => {}
        }
    }
    if !stack.is_empty() {
        recovered = true;
        while let Some(mut elem) = stack.pop() {
            elem.children = fitted(elem.children);
            attach(&mut stack, &mut root, Node::Elem(elem));
        }
    }
    if recovered {
        log::warn!("recovered malformed xml (unclosed or mismatched elements)");
    }
    Ok(root)
}

/// Transcode an XML part to UTF-8 based on its BOM or encoding declaration.
fn to_utf8(bytes: &[u8]) -> std::borrow::Cow<'_, [u8]> {
    use std::borrow::Cow;
    match bytes {
        [0xFF, 0xFE, ..] => {
            let (s, _, _) = encoding_rs::UTF_16LE.decode(bytes);
            Cow::Owned(s.into_owned().into_bytes())
        }
        [0xFE, 0xFF, ..] => {
            let (s, _, _) = encoding_rs::UTF_16BE.decode(bytes);
            Cow::Owned(s.into_owned().into_bytes())
        }
        [0xEF, 0xBB, 0xBF, rest @ ..] => Cow::Borrowed(rest),
        _ => {
            // Sniff a non-UTF-8 encoding declaration in the XML prolog.
            let head = &bytes[..bytes.len().min(200)];
            if let Some(label) = declared_encoding(head)
                && let Some(enc) = encoding_rs::Encoding::for_label(label.as_bytes())
                && enc != encoding_rs::UTF_8
            {
                let (s, _, _) = enc.decode(bytes);
                return Cow::Owned(s.into_owned().into_bytes());
            }
            Cow::Borrowed(bytes)
        }
    }
}

fn declared_encoding(head: &[u8]) -> Option<String> {
    let head = std::str::from_utf8(head).ok()?;
    let idx = head.find("encoding")?;
    let rest = &head[idx + "encoding".len()..];
    let rest = rest.trim_start().strip_prefix('=')?.trim_start();
    let quote = rest.chars().next().filter(|c| *c == '"' || *c == '\'')?;
    let rest = &rest[1..];
    let end = rest.find(quote)?;
    Some(rest[..end].to_string())
}

fn bump_nodes(nodes: &mut usize) -> Result<(), ConvertError> {
    *nodes += 1;
    if *nodes > limits::MAX_XML_NODES {
        return Err(ConvertError::ResourceLimit {
            limit: "max_xml_nodes",
            detail: format!("part exceeds {} xml nodes", limits::MAX_XML_NODES),
        });
    }
    Ok(())
}

/// Whether a closed element is a record [`parse_xml_with`] hands out.
fn detaches(detach: Option<(&str, &str)>, stack: &[Element], elem: &Element) -> bool {
    detach.is_some_and(|(parent, child)| {
        elem.local == child && stack.last().is_some_and(|open| open.local == parent)
    })
}

// Most runs have one or two children. Reserve those slots exactly to
// avoid copying the children to a smaller allocation when the tag closes.
fn push_child(target: &mut Vec<Node>, node: Node) {
    if target.len() < 2 {
        target.reserve_exact(1);
    }
    target.push(node);
}

fn attach(stack: &mut [Element], root: &mut Element, node: Node) {
    let parent = stack.last_mut().unwrap_or(root);
    push_child(&mut parent.children, node);
}

/// ISO/IEC 29500 *Strict* namespace and relationship-type URIs are the
/// Transitional ones re-rooted under `http://purl.oclc.org/ooxml/` with the
/// `2006` version segment dropped. Normalizing to the Transitional family at
/// parse time lets the rest of the crate match a single set of constants.
pub fn normalize_ooxml_uri(uri: &str) -> Option<String> {
    let rest = uri.strip_prefix("http://purl.oclc.org/ooxml/")?;
    let (family, tail) = rest.split_once('/')?;
    Some(format!("http://schemas.openxmlformats.org/{family}/2006/{tail}"))
}

/// markitai: the first OASIS Open Office namespace family (Committee
/// Draft 1.0) used `openoffice` instead of `opendocument`. Normalize only
/// known ODF vocabularies in resolved names, never arbitrary content.
fn legacy_odf(uri: &str) -> Option<&'static str> {
    Some(match uri.strip_prefix("urn:oasis:names:tc:openoffice:xmlns:")? {
        "office:1.0" => ns::OFFICE,
        "text:1.0" => ns::TEXT,
        "table:1.0" => ns::TABLE,
        "drawing:1.0" => ns::DRAW,
        "style:1.0" => ns::STYLE,
        "xsl-fo-compatible:1.0" => ns::FO,
        "presentation:1.0" => ns::PRESENTATION,
        "manifest:1.0" => ns::MANIFEST,
        "svg-compatible:1.0" => ns::SVG_COMPAT,
        "form:1.0" => ns::FORM,
        "chart:1.0" => ns::ODF_CHART,
        _ => return None,
    })
}

fn intern(interner: &mut FastMap<Vec<u8>, Rc<str>>, uri: &[u8]) -> Rc<str> {
    if let Some(rc) = interner.get(uri) {
        return rc.clone();
    }
    let raw = String::from_utf8_lossy(uri).into_owned();
    let rc: Rc<str> = match legacy_odf(&raw) {
        Some(uri) => Rc::from(uri),
        None => Rc::from(normalize_ooxml_uri(&raw).unwrap_or(raw)),
    };
    interner.insert(uri.to_vec(), rc.clone());
    rc
}

/// markitai: Within one scope, consecutive elements and qualified attributes often
/// use a handful of active prefixes. Reuse their resolutions until the binding set
/// changes. The interner remains keyed by the full URI, never by the prefix.
struct Names {
    resolver: NamespaceResolver,
    scopes: Vec<usize>,
    interned: FastMap<Vec<u8>, Rc<str>>,
    locals: Vec<Option<Rc<str>>>,
    prefix_cache: Vec<(String, Rc<str>)>,
    default_uri: Option<Rc<str>>,
    empty: Rc<Vec<Attr>>,
    tags: FastMap<String, Element>,
}

impl Names {
    fn new() -> Self {
        Self {
            resolver: NamespaceResolver::default(),
            scopes: Vec::new(),
            interned: FastMap::default(),
            locals: vec![None; 256],
            prefix_cache: Vec::with_capacity(8),
            default_uri: None,
            empty: Rc::default(),
            tags: FastMap::default(),
        }
    }

    fn local(&mut self, value: &str) -> Local {
        // Bounded 256-slot direct-mapped cache per part so OOXML/ODF
        // vocabularies do not thrash `Rc<str>` allocations.
        let bytes = value.as_bytes();
        let len = bytes.len();
        if len == 0 || len > 64 {
            return Local::from(value);
        }
        let mid = bytes[len >> 1] as usize;
        let h = ((bytes[0] as usize)
            .wrapping_mul(31)
            .wrapping_add(mid.wrapping_mul(17))
            .wrapping_add((bytes[len - 1] as usize).wrapping_mul(7))
            ^ len.wrapping_mul(13))
            & 255;
        let slot = &mut self.locals[h];
        if let Some(name) = slot
            && &**name == value
        {
            return Local(name.clone());
        }
        let fresh = Rc::<str>::from(value);
        *slot = Some(fresh.clone());
        Local(fresh)
    }

    fn start(&mut self, tag: &BytesStart, depth: usize) -> Result<Element, ConvertError> {
        // Most starts have no namespace declarations. Avoid reading their
        // attributes twice. A possible declaration (even in a value) still
        // takes quick-xml's checked path, including its binding limit.
        let raw = tag.attributes_raw();
        if raw.len() >= 5 && raw.as_bytes().contains(&b'x') && raw.contains("xmlns") {
            self.resolver
                .push(tag)
                .map_err(|e| ConvertError::malformed(format!("unparseable xml: {e}")))?;
            self.scopes.push(depth);
            self.bindings_changed();
            return Ok(start_to_element(tag, self));
        }
        // Repeated formatting tags have the same immutable attributes while
        // bindings are unchanged. Keep only short, complete starts in this part.
        let key: &str = tag;
        if raw.is_empty() || key.len() > 256 {
            return Ok(start_to_element(tag, self));
        }
        if let Some(saved) = self.tags.get(key) {
            return Ok(saved.empty_copy());
        }
        let elem = start_to_element(tag, self);
        if self.tags.len() == 128 {
            self.tags.clear();
        }
        self.tags.insert(key.to_owned(), elem.empty_copy());
        Ok(elem)
    }

    fn bindings_changed(&mut self) {
        self.prefix_cache.clear();
        self.default_uri = None;
        self.tags.clear();
    }

    fn close(&mut self, depth: usize) {
        if self.scopes.last() == Some(&depth) {
            self.scopes.pop();
            self.resolver.pop();
            self.bindings_changed();
        }
    }

    fn resolve<'a>(&mut self, name: QName<'a>, element: bool) -> (Option<Rc<str>>, &'a str) {
        let (local, prefix) = name.decompose();
        let local = local.into_inner();
        if prefix.is_none() {
            if !element {
                return (None, local);
            }
            if let Some(uri) = &self.default_uri {
                return (Some(uri.clone()), local);
            }
        }
        if let Some(prefix) = prefix {
            let p = prefix.into_inner();
            for (cached, uri) in &self.prefix_cache {
                if cached == p {
                    return (Some(uri.clone()), local);
                }
            }
        }
        let ResolveResult::Bound(ns) = self.resolver.resolve_prefix(prefix, element) else {
            return (None, local);
        };
        let uri = intern(&mut self.interned, ns.into_inner().as_bytes());
        if let Some(prefix) = prefix {
            if self.prefix_cache.len() < 16 {
                self.prefix_cache.push((prefix.into_inner().to_owned(), uri.clone()));
            }
        } else {
            self.default_uri = Some(uri.clone());
        }
        (Some(uri), local)
    }
}

fn start_to_element(e: &BytesStart, names: &mut Names) -> Element {
    let (ns, local) = names.resolve(e.name(), true);
    let local = names.local(local);
    // markitai: only a capacity hint. An equals sign inside a value can overcount,
    // so cap it and leave parsing, errors and namespace handling to quick-xml.
    let raw = e.attributes_raw();
    if raw.is_empty() {
        return Element { ns, local, attrs: names.empty.clone(), children: Vec::new() };
    }
    let hint = raw.as_bytes().iter().filter(|&&b| b == b'=').take(8).count();
    let mut attrs = Vec::with_capacity(hint);
    for attr in e.attributes() {
        let attr = match attr {
            Ok(a) => a,
            Err(e) => {
                // Malformed attributes degrade to absent, but visibly.
                log::debug!("dropping undecodable attribute: {e}");
                continue;
            }
        };
        // Namespace declarations are consumed by the reader's resolver; the
        // DOM stores only resolved names.
        if attr
            .key
            .into_inner()
            .strip_prefix("xmlns")
            .is_some_and(|r| r.is_empty() || r.starts_with(':'))
        {
            continue;
        }
        let (ans, alocal) = names.resolve(attr.key, false);
        // markitai: a short literal without entities or XML whitespace
        // has nothing to normalize. Attribute parsing and validation still
        // go through quick-xml, including duplicate names.
        let value = if attr.value.len() <= 64
            && attr.value.bytes().all(|b| b.is_ascii_graphic() && b != b'&')
        {
            attr.value.into_owned()
        } else {
            attr.normalized_value(quick_xml::XmlVersion::Implicit1_0)
                .map(|v| v.into_owned())
                .unwrap_or_else(|_| attr.value.clone().into_owned())
        };
        attrs.push(Attr { ns: ans, local: names.local(alocal), value });
    }
    // `mc:Choice/@Requires` holds namespace *prefixes* evaluated in the
    // element's lexical scope (prefixes may be rebound locally). Resolve
    // them to URIs here, where the scope is known, so consumers never need
    // a document-wide prefix map. Unresolvable prefixes stay literal and
    // match no requirement.
    if local == "Choice"
        && ns.as_deref() == Some(ns::MC)
        && let Some(requires) = attrs.iter_mut().find(|a| a.local == "Requires")
    {
        requires.value = requires
            .value
            .split_whitespace()
            .map(|prefix| {
                let probe = format!("{prefix}:x");
                match names.resolver.resolve_element(QName(&probe)).0 {
                    ResolveResult::Bound(namespace) => {
                        let raw = namespace.into_inner().to_owned();
                        normalize_ooxml_uri(&raw).unwrap_or(raw)
                    }
                    _ => prefix.to_string(),
                }
            })
            .collect::<Vec<_>>()
            .join(" ");
    }
    Element { ns, local, attrs: Rc::new(fitted(attrs)), children: Vec::new() }
}

/// markitai: `items` in a vector with no spare capacity. A vector that has
/// some is moved into a new one of its length, not shrunk where it is:
/// macOS 15 frees the tail of a small block very slowly, and a document of
/// 40,000 paragraphs, whose every element was shrunk, took 5.6 seconds to
/// convert there and takes 0.36 this way, in no more memory.
fn fitted<T>(mut items: Vec<T>) -> Vec<T> {
    if items.capacity() == items.len() {
        return items;
    }
    let mut fitted = Vec::with_capacity(items.len());
    fitted.append(&mut items);
    fitted
}

fn push_text(stack: &mut [Element], root: &mut Element, text: String) {
    let target = match stack.last_mut() {
        Some(parent) => &mut parent.children,
        None => &mut root.children,
    };
    if let Some(Node::Text(prev)) = target.last_mut() {
        prev.push_str(&text);
    } else {
        push_child(target, Node::Text(text));
    }
}

/// Resolve entity references quick-xml surfaces as GeneralRef events.
fn resolve_entity(name: &str) -> Option<String> {
    if let Some(num) = name.strip_prefix('#') {
        let code = if let Some(hex) = num.strip_prefix('x').or_else(|| num.strip_prefix('X')) {
            u32::from_str_radix(hex, 16).ok()?
        } else {
            num.parse().ok()?
        };
        return char::from_u32(code).map(String::from);
    }
    let ch = match name {
        "amp" => '&',
        "lt" => '<',
        "gt" => '>',
        "apos" => '\'',
        "quot" => '"',
        "nbsp" => '\u{a0}',
        "shy" => '\u{ad}',
        "mdash" => '\u{2014}',
        "ndash" => '\u{2013}',
        "lsquo" => '\u{2018}',
        "rsquo" => '\u{2019}',
        "ldquo" => '\u{201c}',
        "rdquo" => '\u{201d}',
        "hellip" => '\u{2026}',
        "copy" => '\u{a9}',
        "reg" => '\u{ae}',
        "trade" => '\u{2122}',
        "deg" => '\u{b0}',
        "middot" => '\u{b7}',
        "bull" => '\u{2022}',
        "sect" => '\u{a7}',
        "para" => '\u{b6}',
        "laquo" => '\u{ab}',
        "raquo" => '\u{bb}',
        "times" => '\u{d7}',
        "divide" => '\u{f7}',
        "plusmn" => '\u{b1}',
        "frac12" => '\u{bd}',
        "frac14" => '\u{bc}',
        "eacute" => '\u{e9}',
        "egrave" => '\u{e8}',
        "agrave" => '\u{e0}',
        "ccedil" => '\u{e7}',
        "uuml" => '\u{fc}',
        "ouml" => '\u{f6}',
        "auml" => '\u{e4}',
        "szlig" => '\u{df}',
        "aring" => '\u{e5}',
        "oslash" => '\u{f8}',
        "aelig" => '\u{e6}',
        "euro" => '\u{20ac}',
        "pound" => '\u{a3}',
        "yen" => '\u{a5}',
        "cent" => '\u{a2}',
        _ => return None,
    };
    Some(ch.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_parsed_element_keeps_no_spare_capacity() {
        fn check(element: &Element) {
            assert_eq!(element.attrs.capacity(), element.attrs.len(), "{}", element.local);
            assert_eq!(element.children.capacity(), element.children.len(), "{}", element.local);
            for child in &element.children {
                if let Node::Elem(child) = child {
                    check(child);
                }
            }
        }
        let xml = br#"<body a="1" b="2" c="3"><p><r><t x="1">one</t></r><r/><r/></p><p/><p/><p/><p/><tbl><tr><tc/><tc/><tc/></tr></tbl></body>"#;
        let tree = parse_xml(xml).unwrap();
        let body = tree.child_elems().next().unwrap();
        check(body);
        // The vectors really were longer than Rust first makes them, and shorter.
        assert_eq!(body.children.len(), 6);
        assert_eq!(body.attrs.len(), 3);
        assert_eq!(fitted(Vec::<u8>::with_capacity(8)).capacity(), 0);
        let mut grown = vec![1u8; 5];
        grown.reserve(100);
        assert_eq!((fitted(grown.clone()), fitted(grown).capacity()), (vec![1u8; 5], 5));
    }

    #[test]
    fn detached_records_leave_the_tree_in_document_order() {
        let xml = br#"<worksheet><cols><col min="1"/></cols><sheetData><row r="1"><c r="A1"><v>1</v></c></row><row r="2"/><other><row r="9"/></other></sheetData><row r="0"/></worksheet>"#;
        let mut rows = Vec::new();
        let tree = parse_xml_with(xml, Some(("sheetData", "row")), &mut |row| {
            rows.push(row.attr_unqualified("r").unwrap().to_owned());
        })
        .unwrap();
        // Only a `row` directly inside `sheetData` is handed out, empty or not.
        assert_eq!(rows, ["1", "2"]);
        let sheet = tree.child_elems().next().unwrap();
        let data = sheet.child_elems().find(|e| e.local == "sheetData").unwrap();
        assert_eq!(data.child_elems().map(|e| e.local.as_str()).collect::<Vec<_>>(), ["other"]);
        assert_eq!(sheet.child_elems().filter(|e| e.local == "row").count(), 1);
        // Without a record name the tree is the plain parse.
        let plain = parse_xml(xml).unwrap();
        let data = plain.child_elems().next().unwrap().child_elems().nth(1).unwrap();
        assert_eq!(data.child_elems().count(), 3);
    }

    #[test]
    fn repeated_start_tags_share_only_attributes_in_the_same_scope() {
        let root = parse_xml(
            br#"<d xmlns:p="urn:a">
                <p:r p:v="A&amp;B">one</p:r><p:r p:v="A&amp;B">two</p:r>
                <s xmlns:p="urn:b"><p:r p:v="A&amp;B"/></s>
                <p:r p:v="A&amp;B"/>
            </d>"#,
        )
        .unwrap();
        let d = root.child_elems().next().unwrap();
        let nodes: Vec<_> = d.child_elems().collect();
        assert!(Rc::ptr_eq(&nodes[0].attrs, &nodes[1].attrs));
        assert_eq!(nodes[0].text(), "one");
        assert_eq!(nodes[1].text(), "two");
        let other = nodes[2].child_elems().next().unwrap();
        assert_eq!(other.attr_qualified("urn:b", "v"), Some("A&B"));
        assert_eq!(nodes[3].attr_qualified("urn:a", "v"), Some("A&B"));
    }

    #[test]
    fn resolved_prefix_cannot_leak_across_a_rebinding() {
        let root = parse_xml(
            br#"<p:a xmlns:p="urn:1" xmlns="urn:d">
          <p:b p:v="1"/><p:c xmlns:p="urn:2" p:v="2"><p:d/><e/></p:c>
          <p:f p:v="1"/><p:g xmlns:p="urn:3" p:v="3"/><p:h p:v="1"/>
          <p:i xmlns:p="" p:v="0"/><p:j v="xmlns:p" p:v="1"/>
        </p:a>"#,
        )
        .unwrap();
        for (local, ns) in [
            ("b", "urn:1"),
            ("c", "urn:2"),
            ("f", "urn:1"),
            ("g", "urn:3"),
            ("h", "urn:1"),
            ("j", "urn:1"),
        ] {
            let e = root.first_descendant(ns, local).unwrap();
            assert_eq!(e.attr_qualified(ns, "v"), Some(&ns[4..]));
        }
        assert!(root.first_descendant("urn:2", "d").is_some());
        assert!(root.first_descendant("urn:d", "e").is_some());
        assert!(root.first_descendant("urn:1", "i").is_none());
        assert!(parse_xml(br#"<a xmlns:xml="urn:invalid"/>"#).is_err());
    }

    #[test]
    fn resolves_namespaces_regardless_of_prefix() {
        let xml =
            br#"<x:root xmlns:x="urn:a" xmlns:y="urn:b"><y:kid x:id="1" plain="p"/></x:root>"#;
        let root = parse_xml(xml).unwrap();
        let r = root.find("urn:a", "root").unwrap();
        let kid = r.find("urn:b", "kid").unwrap();
        assert_eq!(kid.attr("urn:a", "id"), Some("1"));
        assert_eq!(kid.attr("urn:whatever", "plain"), Some("p"));
        assert!(r.find("urn:b", "root").is_none());
    }

    #[test]
    fn short_literals_preserve_attribute_normalization_and_scoped_names() {
        let root = parse_xml(
            b"<r xmlns:p='urn:p'><p:empty/><p:v p:id='a=b' \
              text='a\tb\nc&amp;d&#x9;e' xmlns:q='urn:q' q:id='42'/></r>",
        )
        .unwrap();
        let empty = root.first_descendant("urn:p", "empty").unwrap();
        assert!(empty.attrs.is_empty());
        let v = root.first_descendant("urn:p", "v").unwrap();
        assert_eq!(v.attr_qualified("urn:p", "id"), Some("a=b"));
        assert_eq!(v.attr_qualified("urn:q", "id"), Some("42"));
        assert_eq!(v.attr_unqualified("text"), Some("a b c&d\te"));
    }

    #[test]
    fn qualified_and_unqualified_lookups_are_separate() {
        let xml =
            br#"<x:root xmlns:x="urn:a" xmlns:r="urn:r"><x:kid r:id="rel" id="plain"/></x:root>"#;
        let root = parse_xml(xml).unwrap();
        let kid = root.first_descendant("urn:a", "kid").unwrap();
        assert_eq!(kid.attr_qualified("urn:r", "id"), Some("rel"));
        assert_eq!(kid.attr_unqualified("id"), Some("plain"));
        // The lenient lookup prefers the qualified match, while a strict
        // cross-namespace lookup never picks up the unqualified one.
        assert_eq!(kid.attr("urn:r", "id"), Some("rel"));
        assert_eq!(kid.attr_qualified("urn:other", "id"), None);
    }

    #[test]
    fn open_office_draft_names_are_matched_by_uri_not_prefix() {
        let root = parse_xml(
            br#"<a:body xmlns:a="urn:oasis:names:tc:openoffice:xmlns:office:1.0"
          xmlns:q="urn:oasis:names:tc:openoffice:xmlns:text:1.0"
          xmlns:w="urn:oasis:names:tc:openoffice:xmlns:text:1.0-suffix">
          <q:p q:style-name="X"/><w:span/></a:body>"#,
        )
        .unwrap();
        let body = root.find(ns::OFFICE, "body").unwrap();
        assert_eq!(body.find(ns::TEXT, "p").unwrap().attr(ns::TEXT, "style-name"), Some("X"));
        assert!(body.find(ns::TEXT, "span").is_none());
    }

    #[test]
    fn strict_ooxml_namespaces_normalize_to_transitional() {
        assert_eq!(
            normalize_ooxml_uri("http://purl.oclc.org/ooxml/wordprocessingml/main").as_deref(),
            Some(ns::W)
        );
        assert_eq!(
            normalize_ooxml_uri("http://purl.oclc.org/ooxml/officeDocument/relationships")
                .as_deref(),
            Some(ns::R)
        );
        assert_eq!(
            normalize_ooxml_uri(
                "http://purl.oclc.org/ooxml/officeDocument/relationships/officeDocument"
            )
            .as_deref(),
            Some(
                "http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument"
            )
        );
        assert_eq!(normalize_ooxml_uri(ns::W), None);
        assert_eq!(normalize_ooxml_uri("urn:schemas-microsoft-com:vml"), None);

        let xml = br#"<w:document xmlns:w="http://purl.oclc.org/ooxml/wordprocessingml/main"><w:body/></w:document>"#;
        let root = parse_xml(xml).unwrap();
        let doc = root.find(ns::W, "document").unwrap();
        assert!(doc.find(ns::W, "body").is_some());
    }

    #[test]
    fn repeated_local_names_keep_their_bindings_after_rebinding_and_undeclaring() {
        let root =
            parse_xml(br#"<r xmlns="A"><x/><x xmlns="B"><x/></x><x xmlns=""/><x a="a=b"/></r>"#)
                .unwrap();
        let parent = root.find("A", "r").unwrap();
        let kids: Vec<_> = parent.child_elems().collect();
        assert_eq!(kids.len(), 4);
        assert!(kids[0].is("A", "x"));
        assert!(kids[1].is("B", "x"));
        assert!(kids[1].child_elems().next().unwrap().is("B", "x"));
        assert!(kids[2].ns.is_none());
        assert!(kids[3].is("A", "x"));
        assert_eq!(kids[3].attr_unqualified("a"), Some("a=b"));
    }

    #[test]
    fn default_namespace_applies_to_elements_not_attributes() {
        let xml = br#"<root xmlns="urn:d"><kid id="1"/></root>"#;
        let root = parse_xml(xml).unwrap();
        let r = root.find("urn:d", "root").unwrap();
        let kid = r.find("urn:d", "kid").unwrap();
        assert_eq!(kid.attr_any("id"), Some("1"));
    }

    #[test]
    fn requires_prefixes_resolve_in_their_lexical_scope() {
        // M4: the same prefix rebound locally must resolve per element, not
        // through a document-wide first-declaration-wins map.
        let xml = br#"<mc:AlternateContent
            xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006">
            <mc:Choice xmlns:z="urn:one" Requires="z"/>
            <mc:Choice xmlns:z="urn:two" Requires="z unknownprefix"/>
        </mc:AlternateContent>"#;
        let root = parse_xml(xml).unwrap();
        let alt = root.find(ns::MC, "AlternateContent").unwrap();
        let choices: Vec<&Element> = alt.find_all(ns::MC, "Choice").collect();
        assert_eq!(choices[0].attr_any("Requires"), Some("urn:one"));
        assert_eq!(choices[1].attr_any("Requires"), Some("urn:two unknownprefix"));
    }

    #[test]
    fn utf16_with_bom_decodes() {
        let text = "<r a=\"caf\u{e9}\">\u{4f60}\u{597d}</r>";
        let mut bytes = vec![0xFF, 0xFE];
        for unit in text.encode_utf16() {
            bytes.extend_from_slice(&unit.to_le_bytes());
        }
        let root = parse_xml(&bytes).unwrap();
        let r = &root.child_elems().next().unwrap();
        assert_eq!(r.attr_any("a"), Some("caf\u{e9}"));
        assert_eq!(r.text(), "\u{4f60}\u{597d}");
    }

    #[test]
    fn unclosed_elements_recovered() {
        let root = parse_xml(b"<a><b>text").unwrap();
        let a = root.child_elems().next().unwrap();
        assert_eq!(a.local, "a");
        assert_eq!(a.text(), "text");
    }

    #[test]
    fn depth_limit_is_hard_error() {
        let mut xml = Vec::new();
        for _ in 0..(limits::MAX_XML_DEPTH + 2) {
            xml.extend_from_slice(b"<d>");
        }
        let err = parse_xml(&xml).unwrap_err();
        assert!(matches!(err, ConvertError::ResourceLimit { limit: "max_xml_depth", .. }));
    }

    #[test]
    fn deep_dom_traversal_is_iterative() {
        // Just under the cap: descendants/text must not overflow the stack.
        let depth = limits::MAX_XML_DEPTH - 1;
        let mut xml = Vec::new();
        for _ in 0..depth {
            xml.extend_from_slice(b"<d>");
        }
        xml.extend_from_slice(b"leaf");
        for _ in 0..depth {
            xml.extend_from_slice(b"</d>");
        }
        let root = parse_xml(&xml).unwrap();
        assert_eq!(root.text(), "leaf");
        assert_eq!(root.descendants("", "never").count(), 0);
    }
}
