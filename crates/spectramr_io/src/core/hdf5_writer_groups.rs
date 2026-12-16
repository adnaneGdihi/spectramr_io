//! h5py's dataset paths: `create_dataset("a/b")` creates the intermediate group `a`; a leading
//! `/` names the root and repeated slashes are one. The tree is checked in creation order with
//! h5py's refusals (a trailing slash, a name that exists, a path through a dataset), then written
//! bottom-up: every group's header follows its members', so a link always points backward.

use super::error::{Error, Result};
use super::hdf5_writer_meta::Header;
use super::publish::{Counted, write_err};
use std::io::Write;

enum Node<'a> {
    /// The index of a dataset in the caller's list.
    Data(usize),
    Group(Vec<(&'a str, Node<'a>)>),
}

/// The members of the root group, as h5py would create them from the dataset names in order.
pub struct Tree<'a>(Vec<(&'a str, Node<'a>)>);

fn exists() -> Error {
    Error::Value("Unable to synchronously create dataset (name already exists)".into())
}

/// The `/`-joined components of `path`: what [`Tree::group_paths`] lists a group as.
pub fn normal(path: &str) -> String {
    path.split('/')
        .filter(|p| !p.is_empty())
        .collect::<Vec<_>>()
        .join("/")
}

/// The deepest path written; the tree is built, written and dropped recursively, one frame per level.
pub const MAX_COMPONENTS: usize = 256;

/// The components of `name`, refused where h5py refuses or where a component is `.` or `..`.
/// A NUL is refused where h5py silently cuts the name at it.
fn components(name: &str) -> Result<Vec<&str>> {
    if name.is_empty() {
        return Err(Error::Value(format!("dataset name {name:?} is empty")));
    }
    if name.contains('\0') {
        return Err(Error::Value(format!(
            "dataset name {name:?} contains a NUL"
        )));
    }
    let parts: Vec<&str> = name.split('/').filter(|p| !p.is_empty()).collect();
    if parts.len() > MAX_COMPONENTS {
        return Err(Error::Value(format!(
            "dataset name has {} path components; at most {MAX_COMPONENTS} are written",
            parts.len()
        )));
    }
    if parts.is_empty() {
        return Err(exists());
    }
    if name.ends_with('/') {
        return Err(Error::Value(
            "Unable to synchronously create dataset (name parameter cannot be an empty string)"
                .into(),
        ));
    }
    if let Some(p) = parts.iter().find(|p| **p == "." || **p == "..") {
        return Err(Error::Value(format!(
            "dataset name {name:?}: a {p:?} component is not written natively"
        )));
    }
    Ok(parts)
}

impl<'a> Tree<'a> {
    /// The tree of `names` (dataset `i` is `names[i]`), checked in order, then of the `groups`
    /// created explicitly (possibly empty, possibly already implied by a dataset's path).
    pub fn new(names: &[&'a str], groups: &[&'a str]) -> Result<Self> {
        let mut root = Vec::new();
        for (i, name) in names.iter().enumerate() {
            let parts = components(name)?;
            let (last, groups) = parts.split_last().ok_or_else(exists)?;
            let mut at = &mut root;
            for g in groups {
                let k = match at.iter().position(|(n, _)| n == g) {
                    Some(k) => k,
                    None => {
                        at.push((*g, Node::Group(Vec::new())));
                        at.len() - 1
                    }
                };
                at = match &mut at[k].1 {
                    Node::Group(members) => members,
                    Node::Data(_) => {
                        return Err(Error::Type(
                            "Incompatible object (Dataset) already exists".into(),
                        ));
                    }
                };
            }
            if at.iter().any(|(n, _)| n == last) {
                return Err(exists());
            }
            at.push((*last, Node::Data(i)));
        }
        for name in groups {
            let mut at = &mut root;
            for part in components(name)? {
                let k = match at.iter().position(|(n, _)| *n == part) {
                    Some(k) => k,
                    None => {
                        at.push((part, Node::Group(Vec::new())));
                        at.len() - 1
                    }
                };
                at = match &mut at[k].1 {
                    Node::Group(members) => members,
                    Node::Data(_) => return Err(exists()),
                };
            }
        }
        Ok(Tree(root))
    }

    /// The `/`-joined path of every group below the root.
    pub fn group_paths(&self) -> Vec<String> {
        fn walk(members: &[(&str, Node)], prefix: &str, out: &mut Vec<String>) {
            for (name, node) in members {
                if let Node::Group(inner) = node {
                    let p = format!("{prefix}{name}");
                    walk(inner, &format!("{p}/"), out);
                    out.push(p);
                }
            }
        }
        let mut out = Vec::new();
        walk(&self.0, "", &mut out);
        out
    }

    /// Write every group below the root (`addrs[i]`: dataset `i`'s header); returns the root's
    /// links. `attrs` yields the attribute messages of the group at a path, if it has any.
    pub fn write<W: Write>(
        &self,
        c: &mut Counted<W>,
        addrs: &[u64],
        attrs: &mut dyn FnMut(&str) -> Result<Option<Header>>,
    ) -> Result<Vec<(&'a str, u64)>> {
        links(&self.0, "", c, addrs, attrs)
    }
}

fn links<'a, W: Write>(
    members: &[(&'a str, Node<'a>)],
    prefix: &str,
    c: &mut Counted<W>,
    addrs: &[u64],
    attrs: &mut dyn FnMut(&str) -> Result<Option<Header>>,
) -> Result<Vec<(&'a str, u64)>> {
    let mut out = Vec::with_capacity(members.len());
    for (name, node) in members {
        let addr = match node {
            Node::Data(i) => addrs[*i],
            Node::Group(inner) => {
                let path = format!("{prefix}{name}");
                let l = links(inner, &format!("{path}/"), c, addrs, attrs)?;
                let own = attrs(&path)?;
                let mut h = Header::group(&l, own.is_some())?;
                if let Some(a) = own {
                    h.append(a);
                }
                let at = c.n;
                c.write_all(&h.finish()?).map_err(write_err("group"))?;
                at
            }
        };
        out.push((*name, addr));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paths_nest_and_refuse_as_h5py() {
        assert!(Tree::new(&["a/b", "/a//c", "d"], &["e/f", "a"]).is_ok());
        let msg = |names: &[&str]| match Tree::new(names, &[]) {
            Err(Error::Value(m) | Error::Type(m)) => m,
            other => panic!("{:?}", other.is_ok()),
        };
        assert!(msg(&["a", "a/b"]).contains("Incompatible object (Dataset)"));
        assert!(msg(&["a/b", "a"]).contains("name already exists"));
        assert!(msg(&["a/b", "/a/b"]).contains("name already exists"));
        assert!(msg(&["/"]).contains("name already exists"));
        assert!(msg(&["a/"]).contains("empty string"));
        assert!(msg(&["a/./b"]).contains("component"));
    }
}
