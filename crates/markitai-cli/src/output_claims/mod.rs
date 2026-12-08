//! Cooperating CLI writers claim real document members before conversion.
pub(crate) mod dir_cache;
mod leases;
pub(crate) mod ledger;
mod namespace;
mod receipts;
pub(crate) mod sync_group;
pub(crate) mod v2;
pub(crate) use receipts::group::{
    MAX_DOCUMENTS, PreparedDocument, PublicationGroup, RenderedMember,
};

pub(crate) use leases::{
    MemberLeases, PathStep, existing_keys, prepare_namespace_parent, prepare_output_ancestors,
    reserve_keys,
};
use markitai_core::platform::FileId;
pub(crate) use namespace::{MAX_NAMESPACE_PARENTS, NamespaceBatch, PreparedNamespaces};
pub(crate) use receipts::{adopt_owner, reservation_members};
use serde::{Deserialize, Serialize};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Unified coordination epoch handle supporting both v2 (`names-v2/` probe
/// files) and v3 (SQLite WAL session leases with zero per-member files).
#[derive(Clone)]
pub(crate) enum CoordinationEpoch {
    V2(Arc<v2::Epoch>),
    V3(Arc<ledger::V3Epoch>),
}

impl CoordinationEpoch {
    pub(crate) fn validate(&self) -> Result<()> {
        match self {
            Self::V2(epoch) => epoch.validate(),
            Self::V3(epoch) => epoch.validate(),
        }
    }

    pub(crate) fn keys(&self, members: &[String]) -> Result<Vec<FileId>> {
        match self {
            Self::V2(epoch) => epoch.keys(members),
            Self::V3(epoch) => epoch.keys(members),
        }
    }

    pub(crate) fn family_keys(&self, families: &[Vec<String>]) -> Result<Vec<Vec<FileId>>> {
        match self {
            Self::V2(epoch) => epoch.family_keys(families),
            Self::V3(epoch) => epoch.family_keys(families),
        }
    }

    pub(crate) fn ptr_eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::V2(a), Self::V2(b)) => Arc::ptr_eq(a, b),
            (Self::V3(a), Self::V3(b)) => Arc::ptr_eq(a, b),
            _ => false,
        }
    }

    pub(crate) fn is_idle(&self) -> bool {
        match self {
            Self::V2(epoch) => Arc::strong_count(epoch) == 1,
            Self::V3(epoch) => Arc::strong_count(epoch) == 1,
        }
    }

    /// Batch-acquire multiple independent member families in one SQLite WAL
    /// transaction when backed by a v3 epoch. Returns `None` for v2 epochs.
    pub(crate) fn acquire_v3_batch(
        &self,
        original_parent: &Path,
        families: &[Vec<String>],
        allow_symlinks: bool,
        step: &mut PathStep,
    ) -> Option<Result<Vec<Result<MemberLeases>>>> {
        let Self::V3(epoch) = self else {
            return None;
        };
        let batch = match epoch.acquire_batch(families) {
            Ok(batch) => batch,
            Err(error) => return Some(Err(error)),
        };
        let mut leases = Vec::with_capacity(batch.len());
        for (members, item) in families.iter().zip(batch) {
            let entry = item.and_then(|v3_lease| {
                MemberLeases::from_v3_lease(
                    original_parent.to_owned(),
                    members.clone(),
                    allow_symlinks,
                    v3_lease,
                    step,
                )
            });
            leases.push(entry);
        }
        Some(Ok(leases))
    }
}

/// Batch-release all v3 leases held by `claims` in one SQLite WAL transaction
/// per parent directory so dropping a 64-item publication window does 1
/// transaction instead of 64.
pub(crate) fn release_v3_claims(claims: &[Arc<Claim>]) {
    let mut by_epoch: Vec<(Arc<ledger::V3Epoch>, Vec<String>)> = Vec::new();
    for claim in claims {
        if let Some(v3) = claim.leases.v3_lease()
            && let Some((epoch, keys)) = v3.take_for_batch_release()
        {
            if let Some((_, list)) = by_epoch.iter_mut().find(|(e, _)| Arc::ptr_eq(e, epoch)) {
                list.extend(keys.iter().cloned());
            } else {
                by_epoch.push((Arc::clone(epoch), keys.to_vec()));
            }
        }
    }
    for (epoch, keys) in by_epoch {
        epoch.release_keys(&keys);
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Owner {
    pub(crate) generation: String,
    pub(crate) mode: String,
    pub(crate) input: PathBuf,
    pub(crate) output: PathBuf,
    pub(crate) kind: String,
    pub(crate) key: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Policy {
    NoClobber,
    Overwrite,
    RetryOwned,
}

#[derive(Debug)]
pub(crate) enum Error {
    Io(io::Error),
    Invalid(String),
    Busy,
    Ownership(String),
}

pub(crate) type Result<T> = std::result::Result<T, Error>;

impl From<io::Error> for Error {
    fn from(error: io::Error) -> Self {
        Self::Io(error)
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(error) => write!(f, "Output publication failed: {error}"),
            Self::Invalid(message) => write!(f, "Invalid output claim: {message}"),
            Self::Busy => f.write_str("Another process owns the requested output member"),
            Self::Ownership(message) => write!(f, "Output ownership mismatch: {message}"),
        }
    }
}
impl std::error::Error for Error {}

pub(crate) struct Claim {
    leases: MemberLeases,
    owner: Option<Owner>,
    policy: Policy,
    skip: bool,
}

impl Claim {
    /// Observing an existing result is not a write claim. No locks, receipt,
    /// ownership directories or provider work are needed for this decision.
    pub(crate) fn skipped(parent: &Path, allow_symlinks: bool) -> Result<Self> {
        Ok(Self {
            leases: MemberLeases::skipped(parent, allow_symlinks)?,
            owner: None,
            policy: Policy::NoClobber,
            skip: true,
        })
    }

    pub(crate) fn new(
        leases: MemberLeases,
        owner: Option<Owner>,
        policy: Policy,
        skip: bool,
    ) -> Result<Self> {
        if policy == Policy::RetryOwned {
            receipts::verify_owned(
                &leases,
                owner
                    .as_ref()
                    .ok_or_else(|| Error::Invalid("retry requires a native owner".into()))?,
            )?;
        }
        Ok(Self {
            leases,
            owner,
            policy,
            skip,
        })
    }
    pub(crate) fn parent(&self) -> &Path {
        self.leases.parent()
    }
    pub(crate) fn is_skip(&self) -> bool {
        self.skip
    }
    pub(crate) fn members(&self) -> &[String] {
        self.leases.members()
    }
    pub(crate) fn epoch(&self) -> Option<CoordinationEpoch> {
        self.leases.epoch()
    }
    pub(crate) fn keys(&self) -> Vec<FileId> {
        self.leases.keys()
    }
    pub(crate) fn evidence_digest(&self) -> Result<String> {
        receipts::evidence_digest(
            &self.leases,
            self.owner.as_ref().ok_or_else(|| {
                Error::Invalid("publication evidence requires a native owner".into())
            })?,
        )
    }
}

impl markitai_core::output::Publication for Claim {
    fn skip_existing(&self) -> bool {
        self.skip
    }
    fn publish(&self, path: &Path, bytes: &[u8]) -> markitai_core::Result<()> {
        if self.skip {
            return Err(markitai_core::Error::InvalidInput(
                "A skipped output claim cannot publish".into(),
            ));
        }
        receipts::publish(&self.leases, self.owner.as_ref(), self.policy, path, bytes)
            .map_err(|error| markitai_core::Error::Conversion(error.to_string()))
    }
}
