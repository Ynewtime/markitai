use super::{CoordinationEpoch, Error, Result, dir_cache::DirCache, ledger};
use markitai_core::platform::{self, FileId, Status};
use std::ffi::OsStr;
use std::fs::{self, File, OpenOptions, TryLockError};
use std::io;
use std::path::{Component, Path, PathBuf};

const MAX_MEMBERS: usize = 2;
const MAX_MEMBER_BYTES: usize = 1024;

struct Directory {
    path: PathBuf,
    identity: FileId,
    private: bool,
}

struct MemberFile {
    path: PathBuf,
    identity: FileId,
    file: File,
    acquired: bool,
}

impl MemberFile {
    fn acquire(&mut self) -> Result<()> {
        self.file.try_lock().map_err(|error| match error {
            TryLockError::WouldBlock => Error::Busy,
            TryLockError::Error(error) => Error::Io(error),
        })?;
        self.acquired = true;
        Ok(())
    }
}

impl Drop for MemberFile {
    fn drop(&mut self) {
        // Planning-only descriptors never unlock. Partial acquisition and path
        // validation errors release exactly the members successfully claimed.
        if self.acquired {
            let _ = self.file.unlock();
        }
    }
}

/// Each descriptor excludes only the document names this conversion can publish.
/// Lock entries stay in place after release; replacing their inode would split
/// cooperating writers into separate lock domains.
pub(crate) struct MemberLeases {
    prepared: PreparedMembers,
}

impl MemberLeases {
    /// A read-only skip decision holds no member locks and cannot validate a
    /// publication member. Its parent is retained solely for result reporting.
    pub(super) fn skipped(parent: &Path, allow_symlinks: bool) -> Result<Self> {
        let original_parent = std::path::absolute(parent)?;
        let parent = PathStep::default().resolve(&original_parent, allow_symlinks, check_policy)?;
        let parent_identity = directory_metadata(&parent, false)?.id();
        Ok(Self {
            prepared: PreparedMembers {
                original_parent,
                parent,
                parent_identity,
                members: Vec::new(),
                directories: Vec::new(),
                files: Vec::new(),
                allow_symlinks,
                v2: None,
                v3: None,
            },
        })
    }

    pub(crate) fn acquire(parent: &Path, members: &[String], allow_symlinks: bool) -> Result<Self> {
        Self::acquire_with_epoch(parent, members, allow_symlinks, None)
    }

    pub(crate) fn acquire_with_epoch(
        parent: &Path,
        members: &[String],
        allow_symlinks: bool,
        epoch: Option<CoordinationEpoch>,
    ) -> Result<Self> {
        Self::acquire_with_epoch_in(
            parent,
            members,
            allow_symlinks,
            epoch,
            &mut PathStep::default(),
        )
    }

    pub(crate) fn acquire_with_epoch_in(
        parent: &Path,
        members: &[String],
        allow_symlinks: bool,
        epoch: Option<CoordinationEpoch>,
        step: &mut PathStep,
    ) -> Result<Self> {
        let mut prepared =
            PreparedMembers::open_with_epoch(parent, members, allow_symlinks, epoch, true, step)?;
        for member in &mut prepared.files {
            member.acquire()?;
        }
        prepared.check_paths_in(step)?;
        Ok(Self { prepared })
    }

    #[cfg(test)]
    pub(crate) fn acquire_v2(
        parent: &Path,
        members: &[String],
        allow_symlinks: bool,
    ) -> Result<Self> {
        let original = std::path::absolute(parent)?;
        prepare_claim_directories(&original, allow_symlinks)?;
        let resolved = prepare_namespace_parent(&original, allow_symlinks)?;
        let epoch = super::v2::Epoch::new(super::v2::Parent::open(&resolved)?)?;
        Self::acquire_with_epoch(
            parent,
            members,
            allow_symlinks,
            Some(CoordinationEpoch::V2(epoch)),
        )
    }

    pub(super) fn from_v3_lease(
        original_parent: PathBuf,
        members: Vec<String>,
        allow_symlinks: bool,
        v3_lease: ledger::V3Lease,
        step: &mut PathStep,
    ) -> Result<Self> {
        let epoch = v3_lease.epoch();
        let parent = epoch.parent().to_owned();
        let parent_identity = epoch.parent_id();
        let mut members_sorted = members;
        crate::sort::by(&mut members_sorted, String::cmp);
        members_sorted.dedup();
        let prepared = PreparedMembers {
            original_parent,
            parent,
            parent_identity,
            members: members_sorted,
            directories: Vec::new(),
            files: Vec::new(),
            allow_symlinks,
            v2: None,
            v3: Some(v3_lease),
        };
        prepared.check_paths_in(step)?;
        Ok(Self { prepared })
    }

    pub(super) fn v3_lease(&self) -> Option<&ledger::V3Lease> {
        self.prepared.v3.as_ref()
    }

    pub(crate) fn epoch(&self) -> Option<CoordinationEpoch> {
        if let Some(lease) = &self.prepared.v3 {
            Some(CoordinationEpoch::V3(lease.epoch()))
        } else {
            self.prepared
                .v2
                .as_ref()
                .map(|lease| CoordinationEpoch::V2(lease.epoch()))
        }
    }

    pub(crate) fn parent(&self) -> &Path {
        &self.prepared.parent
    }

    pub(crate) fn members(&self) -> &[String] {
        &self.prepared.members
    }

    pub(crate) fn keys(&self) -> Vec<FileId> {
        self.prepared.keys()
    }

    pub(crate) fn validate_member(&self, path: &Path) -> Result<PathBuf> {
        self.prepared.validate_member(path)
    }

    pub(crate) fn validate_member_in(&self, path: &Path, step: &mut PathStep) -> Result<PathBuf> {
        self.prepared.validate_member_in(path, step)
    }

    pub(crate) fn validate_members_in<'a>(
        &self,
        paths: impl IntoIterator<Item = &'a Path>,
        step: &mut PathStep,
    ) -> Result<Vec<PathBuf>> {
        paths
            .into_iter()
            .map(|path| self.prepared.validate_member_in(path, step))
            .collect()
    }

    /// Validate several members as one step, in order, with the same checks
    /// and errors as [`Self::validate_member`] on each. Only the parent chain
    /// observed earlier within this call is reused, never across calls.
    #[cfg(all(test, unix))]
    pub(crate) fn validate_members<'a>(
        &self,
        paths: impl IntoIterator<Item = &'a Path>,
    ) -> Result<Vec<PathBuf>> {
        let mut step = PathStep::default();
        self.validate_members_in(paths, &mut step)
    }
}

/// Return process-local reservation identities without claiming a queued task.
/// These keys are planning hints, never persisted publication authority.
pub(crate) fn reserve_keys(
    parent: &Path,
    members: &[String],
    allow_symlinks: bool,
) -> Result<Vec<FileId>> {
    let prepared = PreparedMembers::open(parent, members, allow_symlinks)?;
    Ok(prepared.keys())
}

/// Observe already established reservation identities without creating any
/// metadata. Missing entries grant no reservation or publication authority.
pub(crate) fn existing_keys(parent: &Path, members: &[String]) -> Result<Vec<FileId>> {
    let volume = directory_metadata(parent, false)?.id().volume;
    let mut path = parent.to_owned();
    for (name, private) in [(".markitai", false), ("ownership", true), ("members", true)] {
        path.push(name);
        match directory_metadata(&path, private) {
            Ok(status) if status.id().volume == volume => (),
            Ok(_) => {
                return Err(Error::Invalid(
                    "output claim metadata must share the output filesystem".into(),
                ));
            }
            Err(Error::Io(error)) if error.kind() == io::ErrorKind::NotFound => {
                return Ok(Vec::new());
            }
            Err(error) => return Err(error),
        }
    }
    let mut keys = Vec::new();
    for name in members {
        validate_name(name)?;
        match platform::status(&path.join(name)) {
            Ok(status) => {
                validate_lock_metadata(&status, volume)?;
                if !keys.contains(&status.id()) {
                    keys.push(status.id());
                }
            }
            Err(error) if error.kind() == io::ErrorKind::NotFound => (),
            Err(error) => return Err(error.into()),
        }
    }
    Ok(keys)
}

struct PreparedMembers {
    original_parent: PathBuf,
    parent: PathBuf,
    parent_identity: FileId,
    members: Vec<String>,
    directories: Vec<Directory>,
    files: Vec<MemberFile>,
    allow_symlinks: bool,
    v2: Option<super::v2::Lease>,
    v3: Option<ledger::V3Lease>,
}

fn should_use_v2_leases(parent: &Path) -> Result<bool> {
    #[cfg(test)]
    if std::env::var_os("MARKITAI_V2_PAUSE").is_some() {
        return Ok(true);
    }
    ledger::has_active_v2_probes(parent)
}

impl PreparedMembers {
    fn open(parent: &Path, members: &[String], allow_symlinks: bool) -> Result<Self> {
        Self::open_with_epoch(
            parent,
            members,
            allow_symlinks,
            None,
            false,
            &mut PathStep::default(),
        )
    }

    fn open_with_epoch(
        parent: &Path,
        members: &[String],
        allow_symlinks: bool,
        epoch: Option<CoordinationEpoch>,
        acquire: bool,
        step: &mut PathStep,
    ) -> Result<Self> {
        if members.is_empty() || members.len() > MAX_MEMBERS {
            return Err(Error::Invalid(
                "one or two output members are required".into(),
            ));
        }
        for member in members {
            validate_name(member)?;
        }
        // Native file identity is required even for an empty destination: a
        // platform without it fails here, before any model work starts with a
        // weaker, pathname-only ownership guarantee.
        let original_parent = std::path::absolute(parent)?;
        if epoch.is_none() {
            prepare_claim_directories(&original_parent, allow_symlinks)?;
        }
        let mut members_sorted = members.to_vec();
        crate::sort::by(&mut members_sorted, String::cmp);
        members_sorted.dedup();

        // Fast path when a verified v3 epoch is already pinned for this parent
        // (the common batch admission path): skip redundant directory walks.
        if acquire && let Some(CoordinationEpoch::V3(v3_epoch)) = &epoch {
            let resolved = step.resolve(&original_parent, allow_symlinks, check_policy)?;
            let parent_identity = step
                .dir_identity(&resolved)
                .map_or_else(|| directory_metadata(&resolved, false).map(|s| s.id()), Ok)?;
            if v3_epoch.parent_id() != parent_identity {
                return Err(Error::Invalid(
                    "reservation epoch belongs to another parent".into(),
                ));
            }
            if !same_parent(&resolved, v3_epoch.parent())? {
                return Err(Error::Invalid(
                    "reservation epoch belongs to another parent".into(),
                ));
            }
            let v3_lease = v3_epoch.acquire(&members_sorted)?;
            let prepared = Self {
                original_parent,
                parent: v3_epoch.parent().to_owned(),
                parent_identity,
                members: members_sorted,
                directories: Vec::new(),
                files: Vec::new(),
                allow_symlinks,
                v2: None,
                v3: Some(v3_lease),
            };
            prepared.check_paths_in(step)?;
            return Ok(prepared);
        }

        let parent = prepare_namespace_parent(&original_parent, allow_symlinks)?;
        let parent_identity = directory_metadata(&parent, false)?.id();
        let mut directories = Vec::with_capacity(3);
        let mut metadata_path = parent.clone();
        for (name, private) in [(".markitai", false), ("ownership", true)] {
            metadata_path.push(name);
            create_metadata_directory(&metadata_path)?;
            let directory_identity = directory_metadata(&metadata_path, private)?.id();
            if directory_identity.volume != parent_identity.volume {
                return Err(Error::Invalid(
                    "output claim metadata must share the output filesystem".into(),
                ));
            }
            directories.push(Directory {
                path: metadata_path.clone(),
                identity: directory_identity,
                private,
            });
        }
        let mut prepared = Self {
            original_parent,
            parent,
            parent_identity,
            members: members_sorted,
            directories,
            files: Vec::with_capacity(MAX_MEMBERS),
            allow_symlinks,
            v2: None,
            v3: None,
        };
        metadata_path.push("members");
        if platform::status(&metadata_path)?.metadata().is_file() {
            if !acquire {
                return Err(Error::Invalid(
                    "v2 reservations require a retained epoch".into(),
                ));
            }
            match epoch {
                Some(CoordinationEpoch::V2(epoch)) => {
                    if epoch.parent().identity() != parent_identity {
                        return Err(Error::Invalid(
                            "reservation epoch belongs to another parent".into(),
                        ));
                    }
                    prepared.v2 = Some(super::v2::Lease::acquire(epoch, &prepared.members)?);
                }
                Some(CoordinationEpoch::V3(epoch)) => {
                    if epoch.parent_id() != parent_identity {
                        return Err(Error::Invalid(
                            "reservation epoch belongs to another parent".into(),
                        ));
                    }
                    prepared.v3 = Some(epoch.acquire(&prepared.members)?);
                }
                None => {
                    if should_use_v2_leases(&prepared.parent)? {
                        let epoch =
                            super::v2::Epoch::new(super::v2::Parent::open(&prepared.parent)?)?;
                        prepared.v2 = Some(super::v2::Lease::acquire(epoch, &prepared.members)?);
                    } else {
                        let epoch = ledger::V3Epoch::open(&prepared.parent)?;
                        prepared.v3 = Some(epoch.acquire(&prepared.members)?);
                    }
                }
            }
            prepared.check_paths_in(step)?;
            return Ok(prepared);
        }
        let member_directory = directory_metadata(&metadata_path, true)?;
        prepared.directories.push(Directory {
            path: metadata_path.clone(),
            identity: member_directory.id(),
            private: true,
        });
        for member in &prepared.members {
            let path = metadata_path.join(member);
            // Check before opening so special files cannot block the acquisition.
            match platform::status(&path) {
                Ok(status) => {
                    validate_lock_metadata(&status, parent_identity.volume)?;
                    let existing_identity = status.id();
                    if prepared
                        .files
                        .iter()
                        .any(|held| held.identity == existing_identity)
                    {
                        continue;
                    }
                }
                Err(error) if error.kind() == io::ErrorKind::NotFound => (),
                Err(error) => return Err(error.into()),
            }
            let mut options = OpenOptions::new();
            options.read(true).write(true).create(true).truncate(false);
            let file = platform::private_file(&mut options).open(&path)?;
            let opened = platform::file_status(&file)?;
            validate_lock_metadata(&opened, parent_identity.volume)?;
            let file_identity = opened.id();
            let named = platform::status(&path)?;
            validate_lock_metadata(&named, parent_identity.volume)?;
            if named.id() != file_identity {
                return Err(Error::Invalid(
                    "output lock changed during acquisition".into(),
                ));
            }
            // Case or Unicode aliases on this filesystem can name the same lock.
            // Do not acquire a second independent descriptor for our own inode.
            if prepared
                .files
                .iter()
                .any(|held| held.identity == file_identity)
            {
                continue;
            }
            prepared.files.push(MemberFile {
                path,
                identity: file_identity,
                file,
                acquired: false,
            });
        }
        prepared.check_paths_in(step)?;
        Ok(prepared)
    }

    fn keys(&self) -> Vec<FileId> {
        if let Some(lease) = &self.v3 {
            lease.keys()
        } else if let Some(lease) = &self.v2 {
            lease.keys()
        } else {
            self.files.iter().map(|member| member.identity).collect()
        }
    }

    /// Resolve the parent only: a permitted leaf symlink remains the entry a
    /// publication replaces, rather than becoming an authority over its target.
    pub(crate) fn validate_member(&self, path: &Path) -> Result<PathBuf> {
        self.validate_member_in(path, &mut PathStep::default())
    }

    fn validate_member_in(&self, path: &Path, step: &mut PathStep) -> Result<PathBuf> {
        let name = path
            .file_name()
            .and_then(OsStr::to_str)
            .ok_or_else(|| Error::Invalid("output member has no valid filename".into()))?;
        validate_name(name)?;
        if !self.members.iter().any(|member| member == name) {
            return Err(Error::Invalid(
                "output path is outside the claimed member set".into(),
            ));
        }
        self.check_paths_in(step)?;
        if !same_parent(
            &step.member_parent(path, self.allow_symlinks, check_member_policy)?,
            &self.parent,
        )? {
            return Err(Error::Invalid(
                "output path is outside the claimed parent".into(),
            ));
        }
        Ok(self.parent.join(name))
    }

    fn check_paths_in(&self, step: &mut PathStep) -> Result<()> {
        let resolved = step.resolve(&self.original_parent, self.allow_symlinks, check_policy)?;
        if !same_parent(&resolved, &self.parent)? {
            return Err(Error::Invalid("claimed output parent changed".into()));
        }
        let observed_id = step.dir_identity(&self.parent).map_or_else(
            || directory_metadata(&self.parent, false).map(|s| s.id()),
            Ok,
        )?;
        if observed_id != self.parent_identity {
            return Err(Error::Invalid("claimed output parent changed".into()));
        }
        if let Some(lease) = &self.v3 {
            if !step.is_v3_validated(self.parent_identity) {
                for directory in &self.directories {
                    if directory_metadata(&directory.path, directory.private)?.id()
                        != directory.identity
                    {
                        return Err(Error::Invalid("output claim directory changed".into()));
                    }
                }
                lease.validate()?;
                step.mark_v3_validated(self.parent_identity);
            }
            return Ok(());
        }
        for directory in &self.directories {
            if directory_metadata(&directory.path, directory.private)?.id() != directory.identity {
                return Err(Error::Invalid("output claim directory changed".into()));
            }
        }
        if let Some(lease) = &self.v2 {
            lease.validate()?;
        }
        for held in &self.files {
            let named = platform::status(&held.path)?;
            validate_lock_metadata(&named, self.parent_identity.volume)?;
            if named.id() != held.identity
                || platform::file_status(&held.file)?.id() != held.identity
            {
                return Err(Error::Invalid("held output lock was replaced".into()));
            }
        }
        Ok(())
    }
}

pub(super) fn validate_name(name: &str) -> Result<()> {
    let mut components = Path::new(name).components();
    if name.len() > MAX_MEMBER_BYTES
        || name.contains('\0')
        || !matches!(components.next(), Some(Component::Normal(value)) if value == OsStr::new(name))
        || components.next().is_some()
    {
        return Err(Error::Invalid(
            "output member must be a bounded direct filename".into(),
        ));
    }
    Ok(())
}

fn check_policy(path: &Path, allow_symlinks: bool) -> Result<()> {
    markitai_core::output::check_user_directory(path, allow_symlinks)
        .map_err(|error| Error::Invalid(error.to_string()))
}

fn check_member_policy(path: &Path, allow_symlinks: bool) -> Result<()> {
    markitai_core::output::check_user_path(path, allow_symlinks)
        .map_err(|error| Error::Invalid(error.to_string()))
}

/// A caller's symlink-policy check, with its own error wording.
pub(crate) type PolicyCheck = fn(&Path, bool) -> Result<()>;

/// Path observations shared by the checks of one validation call. Each method
/// returns exactly what its pair of original calls returns. For an absolute
/// path spelled canonically, with only normal components and no symbolic link
/// at any prefix, the symlink policy has nothing to reject and resolution
/// returns the path itself, so one walk of the prefixes answers both calls.
/// Anything else (a symbolic link anywhere, including a permitted or root-owned
/// one, `..`, a redundant separator, an unexpected error) repeats the original
/// calls verbatim, with their error order. Within the call, prefixes already
/// seen as ordinary entries are not observed again; the next call starts
/// empty, so every protocol step still observes its paths afresh. A Windows
/// path begins with a prefix component and is never canonical here: its
/// resolution also respells names, so it always takes the original calls.
#[derive(Default)]
pub(crate) struct PathStep {
    plain: Vec<PathBuf>,
    use_dir_cache: bool,
    dirs: DirCache,
    validated_v3_parents: Vec<FileId>,
    planned_parents: Vec<(PathBuf, PathBuf)>,
    records_dirs: Vec<(PathBuf, PathBuf, Status)>,
}

impl PathStep {
    /// Create a `PathStep` optimized for multi-item batch steps (admission
    /// windows and publication phases) using the Unix `openat(O_NOFOLLOW)`
    /// `DirCache` so repeated parent/leaf checks share verified directory FDs.
    pub(crate) fn for_batch() -> Self {
        Self {
            use_dir_cache: true,
            ..Self::default()
        }
    }

    pub(crate) fn dir_identity(&mut self, canonical_dir: &Path) -> Option<FileId> {
        if self.use_dir_cache {
            self.dirs.validate_dir(canonical_dir)
        } else {
            None
        }
    }

    pub(crate) fn cached_records_dir(&self, parent: &Path) -> Option<(&Path, &Status)> {
        self.records_dirs
            .iter()
            .find(|(p, _, _)| p == parent)
            .map(|(_, dir, status)| (dir.as_path(), status))
    }

    pub(crate) fn cache_records_dir(&mut self, parent: PathBuf, dir: PathBuf, status: Status) {
        if !self.records_dirs.iter().any(|(p, _, _)| p == &parent) {
            self.records_dirs.push((parent, dir, status));
        }
    }

    pub(crate) fn leaf_exists(&mut self, canonical_parent: &Path, name: &str) -> Result<bool> {
        if self.use_dir_cache
            && let Some(result) = self.dirs.leaf_exists(canonical_parent, name)
        {
            return Ok(result?);
        }
        match fs::symlink_metadata(canonical_parent.join(name)) {
            Ok(_) => Ok(true),
            Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(false),
            Err(error) => Err(error.into()),
        }
    }

    pub(crate) fn is_v3_validated(&self, id: FileId) -> bool {
        self.validated_v3_parents.contains(&id)
    }

    pub(crate) fn mark_v3_validated(&mut self, id: FileId) {
        if !self.validated_v3_parents.contains(&id) {
            self.validated_v3_parents.push(id);
        }
    }

    /// `policy(path, allow)` followed by `resolve_path(path)`.
    pub(crate) fn resolve(
        &mut self,
        path: &Path,
        allow_symlinks: bool,
        policy: PolicyCheck,
    ) -> Result<PathBuf> {
        if let Ok(absolute) = std::path::absolute(path)
            && self.plain(&absolute)
        {
            return Ok(absolute);
        }
        policy(path, allow_symlinks)?;
        Ok(crate::report_store::resolve_path(path)?)
    }

    /// `policy(path, allow)` followed by resolving the path's parent, as member
    /// validation checks a target: the leaf matters to the policy only.
    fn member_parent(
        &mut self,
        path: &Path,
        allow_symlinks: bool,
        policy: PolicyCheck,
    ) -> Result<PathBuf> {
        let requested = path.parent().unwrap_or_else(|| Path::new(""));
        if let (Ok(absolute), Ok(parent)) =
            (std::path::absolute(path), std::path::absolute(requested))
            && absolute.parent() == Some(parent.as_path())
            && canonical(&absolute)
        {
            let leaf_ok = if allow_symlinks {
                true
            } else if self.use_dir_cache
                && let Some(name) = absolute.file_name().and_then(OsStr::to_str)
                && let Some(is_link) = self.dirs.is_leaf_symlink(&parent, name)
            {
                !is_link
            } else {
                !is_symlink(&absolute)
            };
            if leaf_ok && self.plain(&parent) {
                return Ok(parent);
            }
        }
        policy(path, allow_symlinks)?;
        Ok(crate::report_store::resolve_path(requested)?)
    }

    /// Whether every prefix of this canonical absolute path is an ordinary or
    /// absent entry. Both original walks tolerate absent and inaccessible
    /// components; any other error is left to them to report.
    fn plain(&mut self, absolute: &Path) -> bool {
        if !canonical(absolute) {
            return false;
        }
        // In batch mode, validate via Unix `openat(O_NOFOLLOW)` directory-FD
        // cache so repeated checks on the same output tree do zero ancestor
        // walks; in single-shot mode, avoid `openat+fstat+close` overhead.
        if self.use_dir_cache && self.dirs.validate_dir(absolute).is_some() {
            if !self.plain.iter().any(|known| known == absolute) {
                self.plain.push(absolute.to_owned());
            }
            return true;
        }
        let known = self
            .plain
            .iter()
            .filter(|known| absolute.starts_with(known))
            .map(|known| known.components().count())
            .max()
            .unwrap_or(1);
        let mut prefix = PathBuf::new();
        for (index, component) in absolute.components().enumerate() {
            prefix.push(component);
            if index < known {
                continue;
            }
            match fs::symlink_metadata(&prefix) {
                Ok(metadata) if metadata.file_type().is_symlink() => return false,
                Ok(_) => (),
                Err(error)
                    if matches!(
                        error.kind(),
                        io::ErrorKind::NotFound
                            | io::ErrorKind::NotADirectory
                            | io::ErrorKind::PermissionDenied
                    ) => {}
                Err(_) => return false,
            }
        }
        self.plain.push(absolute.to_owned());
        true
    }
}

/// An absolute path whose spelling is exactly its normal components, so its
/// lexical ancestors are the prefixes resolution visits.
fn canonical(path: &Path) -> bool {
    let mut components = path.components();
    components.next() == Some(Component::RootDir)
        && components.all(|component| matches!(component, Component::Normal(_)))
        && path.as_os_str() == path.components().collect::<PathBuf>().as_os_str()
}

fn is_symlink(path: &Path) -> bool {
    fs::symlink_metadata(path).is_ok_and(|metadata| metadata.file_type().is_symlink())
}

/// The directory entry itself (a link is no directory), private when required.
fn directory_metadata(path: &Path, private: bool) -> Result<Status> {
    let status = platform::status(path)?;
    if !status.metadata().is_dir()
        || (private && (!status.private() || !status.owned_by_current_user()))
    {
        return Err(Error::Invalid(
            "output claim directory is not a permitted regular directory".into(),
        ));
    }
    Ok(status)
}

fn validate_lock_metadata(status: &Status, volume: u64) -> Result<()> {
    if !status.metadata().is_file()
        || !status.private()
        || !status.owned_by_current_user()
        || status.id().volume != volume
    {
        return Err(Error::Invalid(
            "output lock must be a private regular file on the output filesystem".into(),
        ));
    }
    if status.links() != 1 {
        return Err(Error::Invalid(
            "output lock must not have multiple hard links".into(),
        ));
    }
    Ok(())
}

fn same_parent(a: &Path, b: &Path) -> Result<bool> {
    Ok(a == b
        || (directory_metadata(a, false)?.id() == directory_metadata(b, false)?.id()
            && platform::canonicalize(a)? == b))
}

/// Preserve the native spelling of an existing parent even on Unix filesystems
/// whose canonical path differs only in case or Unicode normalization.
pub(crate) fn planned_namespace_parent(parent: &Path, allow: bool) -> Result<PathBuf> {
    planned_namespace_parent_in(parent, allow, &mut PathStep::default())
}

pub(crate) fn planned_namespace_parent_in(
    parent: &Path,
    allow: bool,
    step: &mut PathStep,
) -> Result<PathBuf> {
    if let Some((_, cached)) = step
        .planned_parents
        .iter()
        .find(|(requested, _)| requested == parent)
    {
        return Ok(cached.clone());
    }
    let planned = step.resolve(parent, allow, check_policy)?;
    let resolved = if cfg!(target_os = "linux") && step.dir_identity(&planned).is_some() {
        // On Linux, `openat(O_NOFOLLOW | O_DIRECTORY)` on every component
        // guarantees exact canonical spelling (no case/Unicode respelling).
        planned
    } else {
        match platform::status(&planned) {
            Ok(status) if status.metadata().is_dir() => platform::canonicalize(&planned)?,
            Ok(_) => planned,
            Err(error) if error.kind() == io::ErrorKind::NotFound => planned,
            Err(error) => return Err(error.into()),
        }
    };
    step.planned_parents
        .push((parent.to_owned(), resolved.clone()));
    Ok(resolved)
}

// Shared only with namespace preparation. Ancestor creation keeps the original
// immediate synchronization path; the grouped path begins below this parent.
pub(crate) fn prepare_namespace_parent(parent: &Path, allow_symlinks: bool) -> Result<PathBuf> {
    let original_parent = std::path::absolute(parent)?;
    let mut step = PathStep::default();
    let planned_parent = planned_namespace_parent_in(&original_parent, allow_symlinks, &mut step)?;
    let mut created = false;
    create_output_directory(&planned_parent, &mut |dir| {
        created = true;
        sync_new_directory(dir)
    })?;
    if !created && step.plain(&original_parent) && original_parent == planned_parent {
        return Ok(planned_parent);
    }
    check_policy(&original_parent, allow_symlinks)?;
    let parent = platform::canonicalize(&original_parent)?;
    if parent != planned_parent {
        return Err(Error::Invalid(
            "output parent changed while acquiring a claim".into(),
        ));
    }
    Ok(parent)
}

/// Create a claim's missing output directory chain and its `.markitai`,
/// `ownership` and `members` metadata directories, then give every created
/// directory and its parent the immediate path's host synchronization with one
/// ordering fence per volume for the whole set. The fence completes before any
/// lock file exists or any work starts, so nothing later can reach the media
/// without these entries; creating nothing issues no fence, as the immediate
/// path does. Every created directory shares the claimed parent's file system,
/// whose durable acknowledgement fence at publication persists them. The
/// immediate path below still covers directories that another process removes
/// and recreates in between.
fn prepare_claim_directories(parent: &Path, allow_symlinks: bool) -> Result<()> {
    let members = crate::report_store::resolve_path(parent)?.join(".markitai/ownership/members");
    if platform::status(&members).is_ok_and(|status| status.metadata().is_dir()) {
        let mut group = super::sync_group::SyncGroup::new();
        let mut staged = false;
        stage_claim_directories(parent, allow_symlinks, &mut |path| {
            staged = true;
            Ok(group.stage_directory_entry(path)?)
        })?;
        if staged {
            group.commit_ordered()?;
        }
        return Ok(());
    }
    let mut namespace = super::namespace::NamespaceBatch::new();
    namespace.prepare(parent, allow_symlinks)?;
    namespace.commit()?.validate(parent, allow_symlinks)
}

/// Create the claim directories, then stage every created directory and its
/// parent. Staging follows all creation, so each directory's synchronization
/// covers every entry created in it. It also happens when a later check
/// rejects the claim: every directory this call created is synchronized, as
/// the immediate path would have done.
fn stage_claim_directories(
    parent: &Path,
    allow_symlinks: bool,
    stage: &mut dyn FnMut(&Path) -> Result<()>,
) -> Result<()> {
    let mut created = Vec::new();
    let result = create_claim_directories(parent, allow_symlinks, &mut created);
    if !created.is_empty() {
        let mut staged = std::collections::BTreeSet::new();
        for directory in &created {
            staged.insert(directory.clone());
            staged.extend(directory.parent().map(Path::to_owned));
        }
        for path in &staged {
            stage(path)?;
        }
    }
    result
}

/// The creation half of [`prepare_claim_directories`]: each metadata
/// directory is checked as the immediate path checks it (a real directory,
/// private where required, on the output's filesystem) before anything is
/// created inside it.
fn create_claim_directories(
    parent: &Path,
    allow_symlinks: bool,
    created: &mut Vec<PathBuf>,
) -> Result<()> {
    let planned = PathStep::default().resolve(parent, allow_symlinks, check_policy)?;
    create_output_directory(&planned, &mut |directory| {
        created.push(directory.to_owned());
        Ok(())
    })?;
    check_policy(parent, allow_symlinks)?;
    if platform::canonicalize(parent)? != planned {
        return Err(Error::Invalid(
            "output parent changed while acquiring a claim".into(),
        ));
    }
    let volume = directory_metadata(&planned, false)?.id().volume;
    let mut metadata = planned;
    for (name, private) in [(".markitai", false), ("ownership", true), ("members", true)] {
        metadata.push(name);
        if create_metadata_entry(&metadata)? {
            created.push(metadata.clone());
        }
        if directory_metadata(&metadata, private)?.id().volume != volume {
            return Err(Error::Invalid(
                "output claim metadata must share the output filesystem".into(),
            ));
        }
    }
    Ok(())
}

/// Create one private metadata directory without synchronizing it; true when
/// this call created it.
fn create_metadata_entry(path: &Path) -> Result<bool> {
    match platform::private_directory().create(path) {
        Ok(()) => Ok(true),
        Err(error) if error.kind() == io::ErrorKind::AlreadyExists => Ok(false),
        Err(error) => Err(error.into()),
    }
}

fn create_metadata_directory(path: &Path) -> Result<()> {
    match platform::private_directory().create(path) {
        Ok(()) => sync_new_directory(path),
        Err(error) if error.kind() == io::ErrorKind::AlreadyExists => Ok(()),
        Err(error) => Err(error.into()),
    }
}

/// Create every missing output ancestor of these parents before any name probe,
/// claim or dispatch. Each newly created directory and its parent receive the
/// same host synchronization as the immediate path, and one ordering fence per
/// volume covers the whole set: no claim, receipt or document beneath them can
/// reach the media first. Durability follows from the full flush of the
/// admission journal on the same device and, at the latest, from each
/// published document's durable acknowledgement fence on its parent's volume.
/// Existing directories keep their original treatment, and each parent's
/// policy and resolved identity are rechecked. An error, including a failed
/// commit, acknowledges nothing and admits no work.
pub(crate) fn prepare_output_ancestors<'a>(
    parents: impl IntoIterator<Item = &'a Path>,
    allow_symlinks: bool,
) -> Result<()> {
    let mut group = super::sync_group::SyncGroup::new();
    stage_output_ancestors(parents, allow_symlinks, |path| {
        Ok(group.stage_directory_entry(path)?)
    })?;
    group.commit_ordered()?;
    Ok(())
}

fn stage_output_ancestors<'a>(
    parents: impl IntoIterator<Item = &'a Path>,
    allow_symlinks: bool,
    mut stage: impl FnMut(&Path) -> Result<()>,
) -> Result<()> {
    let mut created = Vec::new();
    let mut planned_parents = Vec::new();
    let mut prepared = std::collections::HashSet::new();
    for parent in parents {
        let original = std::path::absolute(parent)?;
        if !prepared.insert(original.clone()) {
            continue;
        }
        let planned = PathStep::default().resolve(&original, allow_symlinks, check_policy)?;
        create_output_directory(&planned, &mut |directory| {
            created.push(directory.to_owned());
            Ok(())
        })?;
        check_policy(&original, allow_symlinks)?;
        if platform::canonicalize(&original)? != planned {
            return Err(Error::Invalid(
                "output parent changed while preparing ancestors".into(),
            ));
        }
        planned_parents.push(planned);
    }
    // Stage only after every creation, so each directory's synchronization
    // covers all entries created in it, including later nested children.
    // Existing directories on each chain below the parents' common prefix are
    // staged too: a crash before an earlier commit could have left them
    // unfenced, and their existence alone is not durability.
    let common = planned_parents.split_first().map(|(first, rest)| {
        rest.iter().fold(first.clone(), |prefix, path| {
            prefix
                .components()
                .zip(path.components())
                .take_while(|(a, b)| a == b)
                .map(|(a, _)| a)
                .collect::<PathBuf>()
        })
    });
    let mut staged = std::collections::BTreeSet::new();
    for directory in &created {
        staged.insert(directory.clone());
        staged.extend(directory.parent().map(Path::to_owned));
    }
    if let Some(common) = &common {
        for parent in &planned_parents {
            staged.extend(
                parent
                    .ancestors()
                    .take_while(|path| path.starts_with(common))
                    .map(Path::to_owned),
            );
        }
    }
    for path in &staged {
        stage(path)?;
    }
    Ok(())
}

fn create_output_directory(
    path: &Path,
    created: &mut dyn FnMut(&Path) -> Result<()>,
) -> Result<()> {
    let mut missing = Vec::new();
    let mut current = path;
    loop {
        match fs::symlink_metadata(current) {
            Ok(metadata) if metadata.is_dir() => break,
            Ok(_) => return Err(Error::Invalid("output parent is not a directory".into())),
            Err(error) if error.kind() == io::ErrorKind::NotFound => {
                missing.push(current.to_owned());
                current = current
                    .parent()
                    .ok_or_else(|| Error::Invalid("output has no directory root".into()))?;
            }
            Err(error) => return Err(error.into()),
        }
    }
    for directory in missing.into_iter().rev() {
        match fs::create_dir(&directory) {
            Ok(()) => created(&directory)?,
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {
                directory_metadata(&directory, false)?;
            }
            Err(error) => return Err(error.into()),
        }
    }
    Ok(())
}

fn sync_new_directory(path: &Path) -> Result<()> {
    platform::sync_directory(path)?;
    if let Some(parent) = path.parent() {
        platform::sync_directory(parent)?;
    }
    Ok(())
}

/// Identity, exclusion, staging and kill-release decisions run everywhere;
/// tests that substitute symbolic links or change mode bits are Unix-only.
#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(unix)]
    use std::os::unix::fs::{PermissionsExt, symlink};
    use std::process::{Child, Command, Stdio};
    use std::time::{Duration, Instant};

    #[test]
    fn grouped_ancestors_stage_each_new_directory_and_parent_once_then_commit() {
        let dir = tempfile::tempdir().unwrap();
        let root = platform::canonicalize(dir.path()).unwrap();
        fs::create_dir(root.join("existing")).unwrap();
        let parents = [
            root.join("a/b/c"),
            root.join("a/b/d"),
            root.join("existing"),
            root.join("existing/new"),
            root.join("a/b/c"),
        ];
        let mut staged = Vec::new();
        stage_output_ancestors(parents.iter().map(PathBuf::as_path), false, |path| {
            // Every directory already exists: staging follows all creation.
            assert!(parents.iter().all(|parent| parent.is_dir()));
            staged.push(path.to_owned());
            Ok(())
        })
        .unwrap();
        let count = staged.len();
        staged.sort();
        staged.dedup();
        assert_eq!(staged.len(), count, "a directory was staged twice");
        let expected: std::collections::BTreeSet<_> =
            ["", "a", "a/b", "a/b/c", "a/b/d", "existing", "existing/new"]
                .iter()
                .map(|name| {
                    if name.is_empty() {
                        root.clone()
                    } else {
                        root.join(name)
                    }
                })
                .collect();
        assert_eq!(
            staged
                .into_iter()
                .collect::<std::collections::BTreeSet<_>>(),
            expected
        );
        for parent in &parents {
            assert!(parent.is_dir());
        }
        // A later run finds everything established and stages nothing.
        // A later run re-stages the established chains below the common
        // prefix: existence after a possible crash is not durability.
        let mut again = std::collections::BTreeSet::new();
        stage_output_ancestors(parents.iter().map(PathBuf::as_path), false, |path| {
            assert!(again.insert(path.to_owned()), "staged twice");
            Ok(())
        })
        .unwrap();
        assert_eq!(again, expected);
        // The chain stops at the parents' common prefix inside the output tree.
        let deep = [root.join("x/y/p1"), root.join("x/y/p2/q")];
        let mut bounded = std::collections::BTreeSet::new();
        stage_output_ancestors(deep.iter().map(PathBuf::as_path), false, |path| {
            bounded.insert(path.to_owned());
            Ok(())
        })
        .unwrap();
        let expected_deep: std::collections::BTreeSet<_> =
            ["x", "x/y", "x/y/p1", "x/y/p2", "x/y/p2/q"]
                .iter()
                .map(|name| root.join(name))
                .chain([root.clone()])
                .collect();
        // Newly created x and its parent root are staged; above the prefix
        // x/y nothing pre-existing is added on a rerun.
        assert_eq!(bounded, expected_deep);
        let mut rerun = std::collections::BTreeSet::new();
        stage_output_ancestors(deep.iter().map(PathBuf::as_path), false, |path| {
            rerun.insert(path.to_owned());
            Ok(())
        })
        .unwrap();
        let expected_rerun: std::collections::BTreeSet<_> = ["x/y", "x/y/p1", "x/y/p2", "x/y/p2/q"]
            .iter()
            .map(|name| root.join(name))
            .collect();
        assert_eq!(rerun, expected_rerun);
        // The real group completes its media fence for new directories.
        let real = root.join("real-group/x");
        prepare_output_ancestors([real.as_path()], false).unwrap();
        assert!(real.is_dir());
    }

    #[cfg(unix)]
    fn original_resolve(path: &Path, allow: bool) -> std::result::Result<PathBuf, String> {
        check_policy(path, allow).map_err(|error| error.to_string())?;
        crate::report_store::resolve_path(path).map_err(|error| Error::from(error).to_string())
    }

    #[cfg(unix)]
    fn original_member(path: &Path, allow: bool) -> std::result::Result<PathBuf, String> {
        check_member_policy(path, allow).map_err(|error| error.to_string())?;
        crate::report_store::resolve_path(path.parent().unwrap_or_else(|| Path::new("")))
            .map_err(|error| Error::from(error).to_string())
    }

    #[cfg(unix)]
    #[test]
    fn one_walk_answers_exactly_what_the_policy_and_resolution_pair_answers() {
        let temp = tempfile::tempdir().unwrap();
        let root = platform::canonicalize(temp.path()).unwrap();
        fs::create_dir_all(root.join("real/deep")).unwrap();
        fs::create_dir_all(root.join("other/deep")).unwrap();
        symlink(root.join("real"), root.join("link")).unwrap();
        symlink(root.join("real/deep"), root.join("real/inner-link")).unwrap();
        symlink("relative-target", root.join("real/relative-link")).unwrap();
        fs::write(root.join("file"), b"x").unwrap();
        symlink("loop-b", root.join("loop-a")).unwrap();
        symlink("loop-a", root.join("loop-b")).unwrap();
        symlink(root.join("file"), root.join("real/leaf-link.md")).unwrap();
        symlink(root.join("missing"), root.join("dangling")).unwrap();
        fs::create_dir_all(root.join("locked/inner")).unwrap();
        let mut cases: Vec<PathBuf> = [
            "",
            "real",
            "real/deep",
            "real/deep/missing/tail",
            "missing/child",
            "link",
            "link/deep",
            "link/leaf.md",
            "real/inner-link/x.md",
            "real/relative-link/x.md",
            "real/../real/deep",
            "real/./deep",
            "real/deep/",
            "real//deep",
            "file/child",
            "file/child/x.md",
            "loop-a/x.md",
            "dangling/x.md",
            "locked/inner",
            "locked/inner/x.md",
            "real/leaf-link.md",
            "real/deep/leaf.md",
        ]
        .iter()
        .map(|case| {
            if case.is_empty() {
                root.clone()
            } else {
                root.join(case)
            }
        })
        .collect();
        cases.extend([
            PathBuf::new(),
            PathBuf::from("relative/child.md"),
            PathBuf::from("x.md"),
            // On macOS /var is a root-owned symbolic link: allowed above the leaf.
            temp.path().join("real/deep"),
            temp.path().join("real/deep/x.md"),
        ]);
        // Searchable no more: lstat below it is denied (unless run as root).
        fs::set_permissions(root.join("locked"), fs::Permissions::from_mode(0o000)).unwrap();
        let mut compared = 0;
        for allow in [false, true] {
            for case in &cases {
                let mut step = PathStep::default();
                let expected = original_resolve(case, allow);
                for _ in 0..2 {
                    // The second answer comes from the same step's observations.
                    let fused = step
                        .resolve(case, allow, check_policy)
                        .map_err(|error| error.to_string());
                    assert_eq!(fused, expected, "resolve {case:?} allow={allow}");
                }
                let expected = original_member(case, allow);
                for _ in 0..2 {
                    let fused = step
                        .member_parent(case, allow, check_member_policy)
                        .map_err(|error| error.to_string());
                    assert_eq!(fused, expected, "member {case:?} allow={allow}");
                }
                compared += 1;
            }
            // Earlier ordinary prefixes never hide a link on a later branch.
            let mut step = PathStep::default();
            step.resolve(&root.join("real/deep"), allow, check_policy)
                .unwrap();
            for case in ["real/inner-link/x.md", "link/deep", "real/leaf-link.md"] {
                let case = root.join(case);
                assert_eq!(
                    step.resolve(&case, allow, check_policy)
                        .map_err(|error| error.to_string()),
                    original_resolve(&case, allow)
                );
                assert_eq!(
                    step.member_parent(&case, allow, check_member_policy)
                        .map_err(|error| error.to_string()),
                    original_member(&case, allow)
                );
            }
        }
        fs::set_permissions(root.join("locked"), fs::Permissions::from_mode(0o755)).unwrap();
        assert_eq!(compared, cases.len() * 2);
        // The fast walk is actually taken for an ordinary canonical path.
        let mut step = PathStep::default();
        let deep = root.join("real/deep");
        assert_eq!(step.resolve(&deep, false, check_policy).unwrap(), deep);
        assert_eq!(step.plain, [deep]);
    }

    #[cfg(unix)]
    #[test]
    fn a_new_step_observes_a_trusted_link_substituted_after_an_earlier_walk() {
        let temp = tempfile::tempdir().unwrap();
        let root = platform::canonicalize(temp.path()).unwrap();
        let path = root.join("tree/out");
        fs::create_dir_all(&path).unwrap();
        PathStep::default()
            .resolve(&path, false, check_policy)
            .unwrap();
        fs::rename(root.join("tree"), root.join("moved")).unwrap();
        symlink(root.join("moved"), root.join("tree")).unwrap();
        assert_eq!(
            PathStep::default()
                .resolve(&path, false, check_policy)
                .unwrap(),
            root.join("moved/out")
        );
        let lease = acquire_legacy(&path, &names(&["a.md"]), false).unwrap();
        assert_eq!(lease.parent(), root.join("moved/out"));
    }

    #[cfg(unix)]
    #[test]
    fn an_ancestor_swapped_for_a_symlink_after_claiming_is_rejected_at_every_check() {
        let temp = tempfile::tempdir().unwrap();
        let root = platform::canonicalize(temp.path()).unwrap();
        let parent = root.join("tree/out");
        let members = names(&["x.md", "x.llm.md"]);
        let lease = acquire_legacy(&parent, &members, false).unwrap();
        let paths = [parent.join("x.md"), parent.join("x.llm.md")];
        lease.validate_member(&paths[0]).unwrap();
        lease
            .validate_members(paths.iter().map(PathBuf::as_path))
            .unwrap();
        // Same physical directory, but now reached through a symbolic link.
        fs::rename(root.join("tree"), root.join("moved")).unwrap();
        symlink(root.join("moved"), root.join("tree")).unwrap();
        for error in [
            lease.validate_member(&paths[0]).unwrap_err(),
            lease.validate_member(&paths[1]).unwrap_err(),
            lease
                .validate_members(paths.iter().map(PathBuf::as_path))
                .unwrap_err(),
        ] {
            assert!(
                error.to_string().contains("claimed output parent changed")
                    || error.to_string().contains("document leaf is a link"),
                "{error}"
            );
        }
        // Restoring the real directory restores validation: nothing was cached.
        fs::remove_file(root.join("tree")).unwrap();
        fs::rename(root.join("moved"), root.join("tree")).unwrap();
        lease.validate_member(&paths[0]).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn a_permitted_symlink_retargeted_after_claiming_no_longer_reaches_the_claim() {
        let temp = tempfile::tempdir().unwrap();
        let root = platform::canonicalize(temp.path()).unwrap();
        for side in ["first", "second"] {
            fs::create_dir_all(root.join(side).join("out")).unwrap();
        }
        symlink(root.join("first"), root.join("link")).unwrap();
        let parent = root.join("link/out");
        let lease = acquire_legacy(&parent, &names(&["x.md"]), true).unwrap();
        assert_eq!(lease.parent(), root.join("first/out"));
        lease.validate_member(&parent.join("x.md")).unwrap();
        fs::remove_file(root.join("link")).unwrap();
        symlink(root.join("second"), root.join("link")).unwrap();
        let error = lease.validate_member(&parent.join("x.md")).unwrap_err();
        assert!(error.to_string().contains("parent changed"), "{error}");
        assert!(
            lease
                .validate_members([parent.join("x.md").as_path()])
                .is_err()
        );
        assert_eq!(fs::read_dir(root.join("second/out")).unwrap().count(), 0);
    }

    #[cfg(unix)]
    #[test]
    fn a_member_swapped_for_a_symlink_is_rejected_unless_permitted() {
        let temp = tempfile::tempdir().unwrap();
        let root = platform::canonicalize(temp.path()).unwrap();
        let outside = root.join("outside.txt");
        fs::write(&outside, b"private").unwrap();
        let parent = root.join("out");
        let target = parent.join("x.md");
        let lease = acquire_legacy(&parent, &names(&["x.md"]), false).unwrap();
        lease.validate_member(&target).unwrap();
        symlink(&outside, &target).unwrap();
        let error = lease.validate_member(&target).unwrap_err();
        assert!(
            error.to_string().contains("claimed output parent changed")
                || error.to_string().contains("document leaf is a link"),
            "{error}"
        );
        assert!(lease.validate_members([target.as_path()]).is_err());
        drop(lease);
        let permitted = acquire_legacy(&parent, &names(&["x.md"]), true).unwrap();
        assert_eq!(permitted.validate_member(&target).unwrap(), target);
        assert_eq!(fs::read(outside).unwrap(), b"private");
    }

    #[test]
    fn claim_and_ancestor_creation_order_without_a_durable_fence() {
        use crate::output_claims::sync_group::take_commits;
        let temp = tempfile::tempdir().unwrap();
        let root = platform::canonicalize(temp.path()).unwrap();
        take_commits();
        let lease = acquire_legacy(&root.join("new/out"), &names(&["a.md"]), false);
        assert_eq!(take_commits(), ["ordered"]);
        drop(lease);
        // Nothing created, nothing fenced.
        let lease = acquire_legacy(&root.join("new/out"), &names(&["a.md"]), false);
        assert!(take_commits().is_empty());
        drop(lease);
        prepare_output_ancestors([root.join("x/y").as_path()], false).unwrap();
        assert_eq!(take_commits(), ["ordered"]);
    }

    #[cfg(unix)]
    #[test]
    fn grouped_ancestors_fail_on_policy_file_or_staging_errors() {
        let dir = tempfile::tempdir().unwrap();
        let root = platform::canonicalize(dir.path()).unwrap();
        fs::create_dir(root.join("real")).unwrap();
        symlink(root.join("missing"), root.join("link")).unwrap();
        fs::write(root.join("file"), b"x").unwrap();
        let linked = root.join("link/child");
        assert!(stage_output_ancestors([linked.as_path()], false, |_| Ok(())).is_err());
        assert!(!root.join("real/child").exists());
        assert!(prepare_output_ancestors([linked.as_path()], false).is_err());
        fs::remove_file(root.join("link")).unwrap();
        symlink(root.join("real"), root.join("link")).unwrap();
        // Trusted links resolve first, so staging never opens a link itself.
        prepare_output_ancestors([linked.as_path()], false).unwrap();
        assert!(root.join("real/child").is_dir());
        let under_file = root.join("file/child");
        assert!(stage_output_ancestors([under_file.as_path()], false, |_| Ok(())).is_err());
        let staging = root.join("staging-fails");
        let error = stage_output_ancestors([staging.as_path()], false, |_| {
            Err(Error::Invalid("injected host sync failure".into()))
        })
        .unwrap_err();
        assert!(error.to_string().contains("injected host sync failure"));
    }

    fn prepare_legacy(parent: &Path, allow: bool) -> Result<()> {
        let mut sync = super::super::sync_group::SyncGroup::new();
        let mut staged = false;
        stage_claim_directories(parent, allow, &mut |path| {
            staged = true;
            Ok(sync.stage_directory_entry(path)?)
        })?;
        if staged {
            sync.commit_ordered()?;
        }
        Ok(())
    }
    fn acquire_legacy(parent: &Path, members: &[String], allow: bool) -> Result<MemberLeases> {
        if members.is_empty()
            || members.len() > MAX_MEMBERS
            || members.iter().any(|name| validate_name(name).is_err())
        {
            return MemberLeases::acquire(parent, members, allow);
        }
        prepare_legacy(parent, allow)?;
        MemberLeases::acquire(parent, members, allow)
    }
    fn reserve_legacy(parent: &Path, members: &[String], allow: bool) -> Result<Vec<FileId>> {
        prepare_legacy(parent, allow)?;
        super::reserve_keys(parent, members, allow)
    }

    fn names(values: &[&str]) -> Vec<String> {
        values.iter().map(|value| (*value).to_owned()).collect()
    }

    fn lock_path(parent: &Path, member: &str) -> PathBuf {
        parent.join(".markitai/ownership/members").join(member)
    }

    struct ChildGuard(Child);

    impl Drop for ChildGuard {
        fn drop(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }

    #[test]
    fn independent_members_share_a_parent_but_overlapping_families_are_busy() {
        let temp = tempfile::tempdir().unwrap();
        let first = acquire_legacy(temp.path(), &names(&["x.md", "x.llm.md"]), false).unwrap();
        let independent =
            acquire_legacy(temp.path(), &names(&["y.md", "y.llm.md"]), false).unwrap();
        assert!(matches!(
            acquire_legacy(temp.path(), &names(&["x.llm.md", "x.llm.llm.md"]), false),
            Err(Error::Busy)
        ));
        drop(first);
        assert!(acquire_legacy(temp.path(), &names(&["x.llm.md", "x.llm.llm.md"]), false).is_ok());
        drop(independent);
    }

    #[test]
    fn partial_acquisition_releases_prior_locks_without_removing_entries() {
        let temp = tempfile::tempdir().unwrap();
        let _busy = acquire_legacy(temp.path(), &names(&["z.md"]), false).unwrap();
        assert!(matches!(
            acquire_legacy(temp.path(), &names(&["a.md", "z.md"]), false),
            Err(Error::Busy)
        ));
        let before = platform::status(&lock_path(temp.path(), "a.md"))
            .unwrap()
            .id();
        let available = acquire_legacy(temp.path(), &names(&["a.md"]), false).unwrap();
        drop(available);
        assert_eq!(
            platform::status(&lock_path(temp.path(), "a.md"))
                .unwrap()
                .id(),
            before
        );
    }

    #[test]
    fn invalid_member_sets_do_not_create_the_output_tree() {
        let temp = tempfile::tempdir().unwrap();
        let output = temp.path().join("missing/deep/output");
        for invalid in [
            "",
            ".",
            "..",
            "../escape.md",
            "sub/file.md",
            "/absolute.md",
            "name/",
            "bad\0name",
        ] {
            assert!(acquire_legacy(&output, &names(&[invalid]), false).is_err());
            assert!(!output.exists());
        }
        assert!(acquire_legacy(&output, &[], false).is_err());
        assert!(acquire_legacy(&output, &names(&["a", "b", "c"]), false).is_err());
        assert!(acquire_legacy(&output, &["a".repeat(MAX_MEMBER_BYTES + 1)], false).is_err());
        assert!(!output.exists());
    }

    #[cfg(unix)]
    #[test]
    fn parent_aliases_share_locks_and_original_spelling_obeys_policy() {
        let temp = tempfile::tempdir().unwrap();
        let physical = temp.path().join("physical");
        let alias = temp.path().join("alias");
        fs::create_dir(&physical).unwrap();
        symlink(&physical, &alias).unwrap();
        let lease = acquire_legacy(&alias, &names(&["a.md"]), false).unwrap();
        assert_eq!(lease.parent(), platform::canonicalize(&physical).unwrap());
        assert!(matches!(
            acquire_legacy(&physical, &names(&["a.md"]), false),
            Err(Error::Busy)
        ));
        assert_eq!(
            lease.validate_member(&alias.join("a.md")).unwrap(),
            lease.parent().join("a.md")
        );
    }

    #[cfg(unix)]
    #[test]
    fn a_trusted_link_can_be_rebuilt_for_the_same_parent_but_not_retargeted() {
        let temp = tempfile::tempdir().unwrap();
        let first = temp.path().join("first");
        let second = temp.path().join("second");
        let alias = temp.path().join("alias");
        fs::create_dir(&first).unwrap();
        fs::create_dir(&second).unwrap();
        symlink(&first, &alias).unwrap();
        let lease = acquire_legacy(&alias, &names(&["a.md"]), false).unwrap();
        fs::remove_file(&alias).unwrap();
        symlink(&first, &alias).unwrap();
        lease.validate_member(&alias.join("a.md")).unwrap();
        fs::remove_file(&alias).unwrap();
        symlink(&second, &alias).unwrap();
        let error = lease
            .validate_member(&alias.join("a.md"))
            .unwrap_err()
            .to_string();
        assert!(error.contains("claimed output parent changed"), "{error}");
        assert!(!second.join(".markitai").exists());
    }

    fn staged_set(parent: &Path) -> (Result<()>, Vec<PathBuf>) {
        let mut staged = Vec::new();
        let result = stage_claim_directories(parent, false, &mut |path| {
            // Every creation precedes staging: the deepest level already exists.
            assert!(parent.join(".markitai/ownership/members").is_dir());
            staged.push(path.to_owned());
            Ok(())
        });
        (result, staged)
    }

    #[test]
    fn claim_directories_stage_created_directories_and_parents_after_all_creation() {
        let temp = tempfile::tempdir().unwrap();
        let root = platform::canonicalize(temp.path()).unwrap();
        let parent = root.join("new/out");
        let (result, staged) = staged_set(&parent);
        result.unwrap();
        let expected: Vec<PathBuf> = [
            "",
            "new",
            "new/out",
            "new/out/.markitai",
            "new/out/.markitai/ownership",
            "new/out/.markitai/ownership/members",
        ]
        .iter()
        .map(|suffix| {
            if suffix.is_empty() {
                root.clone()
            } else {
                root.join(suffix)
            }
        })
        .collect();
        assert_eq!(staged, expected);
        // Everything exists now: nothing is created, nothing staged, no fence.
        let (result, staged) = staged_set(&parent);
        result.unwrap();
        assert!(staged.is_empty());
        // Only the deeper levels are new.
        fs::remove_dir(parent.join(".markitai/ownership/members")).unwrap();
        fs::remove_dir(parent.join(".markitai/ownership")).unwrap();
        let (result, staged) = staged_set(&parent);
        result.unwrap();
        assert_eq!(
            staged,
            [
                ".markitai",
                ".markitai/ownership",
                ".markitai/ownership/members"
            ]
            .iter()
            .map(|suffix| parent.join(suffix))
            .collect::<Vec<_>>()
        );
    }

    #[test]
    fn a_fresh_nested_parent_gets_its_chain_and_private_metadata_in_one_step() {
        let temp = tempfile::tempdir().unwrap();
        let parent = temp.path().join("new/deeper/out");
        let lease = acquire_legacy(&parent, &names(&["a.md"]), false).unwrap();
        assert!(lease.parent().ends_with("new/deeper/out"));
        for suffix in [".markitai/ownership", ".markitai/ownership/members"] {
            assert!(platform::status(&parent.join(suffix)).unwrap().private());
            #[cfg(unix)]
            assert_eq!(
                fs::metadata(parent.join(suffix))
                    .unwrap()
                    .permissions()
                    .mode()
                    & 0o777,
                0o700
            );
        }
        assert!(lock_path(&parent, "a.md").is_file());
        drop(lease);
        // A second acquisition finds everything in place.
        acquire_legacy(&parent, &names(&["a.md"]), false).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn a_symlinked_private_metadata_level_is_rejected_before_anything_is_created_in_it() {
        let temp = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        fs::create_dir(temp.path().join(".markitai")).unwrap();
        symlink(outside.path(), temp.path().join(".markitai/ownership")).unwrap();
        assert!(acquire_legacy(temp.path(), &names(&["a.md"]), true).is_err());
        assert!(!outside.path().join("members").exists());
        assert_eq!(fs::read_dir(outside.path()).unwrap().count(), 0);
    }

    #[cfg(unix)]
    #[test]
    fn metadata_symlinks_and_nonprivate_locks_never_gain_authority() {
        let temp = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        symlink(outside.path(), temp.path().join(".markitai")).unwrap();
        assert!(acquire_legacy(temp.path(), &names(&["a.md"]), true).is_err());
        assert!(!outside.path().join("ownership").exists());
        fs::remove_file(temp.path().join(".markitai")).unwrap();
        let lease = acquire_legacy(temp.path(), &names(&["a.md"]), false).unwrap();
        let path = lock_path(temp.path(), "a.md");
        assert_eq!(
            fs::metadata(&path).unwrap().permissions().mode() & 0o777,
            0o600
        );
        for suffix in [".markitai/ownership", ".markitai/ownership/members"] {
            assert_eq!(
                fs::metadata(temp.path().join(suffix))
                    .unwrap()
                    .permissions()
                    .mode()
                    & 0o777,
                0o700
            );
        }
        drop(lease);
        fs::set_permissions(&path, fs::Permissions::from_mode(0o644)).unwrap();
        assert!(acquire_legacy(temp.path(), &names(&["a.md"]), false).is_err());
        assert_eq!(
            fs::metadata(&path).unwrap().permissions().mode() & 0o777,
            0o644
        );
        fs::remove_file(&path).unwrap();
        let outside_file = outside.path().join("untouched");
        fs::write(&outside_file, b"private data").unwrap();
        symlink(&outside_file, &path).unwrap();
        assert!(acquire_legacy(temp.path(), &names(&["a.md"]), true).is_err());
        assert_eq!(fs::read(outside_file).unwrap(), b"private data");
    }

    #[test]
    fn a_replaced_lock_or_unclaimed_path_is_rejected_before_publication() {
        let temp = tempfile::tempdir().unwrap();
        let lease = acquire_legacy(temp.path(), &names(&["a.md"]), false).unwrap();
        assert!(lease.validate_member(&temp.path().join("b.md")).is_err());
        assert!(
            lease
                .validate_member(&temp.path().join("elsewhere/a.md"))
                .is_err()
        );
        let path = lock_path(temp.path(), "a.md");
        fs::rename(&path, path.with_extension("old")).unwrap();
        let replacement = tempfile::NamedTempFile::new_in(path.parent().unwrap()).unwrap();
        replacement.persist(&path).unwrap();
        assert!(lease.validate_member(&temp.path().join("a.md")).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn permitted_leaf_symlinks_are_not_resolved_into_their_targets() {
        let temp = tempfile::tempdir().unwrap();
        let outside = tempfile::NamedTempFile::new().unwrap();
        let target = temp.path().join("a.md");
        symlink(outside.path(), &target).unwrap();
        let lease = acquire_legacy(temp.path(), &names(&["a.md"]), true).unwrap();
        assert_eq!(
            lease.validate_member(&target).unwrap(),
            lease.parent().join("a.md")
        );
        drop(lease);
        let lease = acquire_legacy(temp.path(), &names(&["a.md"]), false).unwrap();
        assert!(lease.validate_member(&target).is_err());
    }

    #[test]
    fn actual_filesystem_aliases_do_not_self_conflict() {
        let temp = tempfile::tempdir().unwrap();
        for pair in [["Alias.md", "alias.md"], ["caf\u{e9}.md", "cafe\u{301}.md"]] {
            let first = acquire_legacy(temp.path(), &names(&[pair[0]]), false).unwrap();
            let first_identity = platform::status(&lock_path(temp.path(), pair[0]))
                .unwrap()
                .id();
            let alias_identity = platform::status(&lock_path(temp.path(), pair[1]))
                .ok()
                .map(|status| status.id());
            if alias_identity == Some(first_identity) {
                assert_eq!(
                    reserve_legacy(temp.path(), &names(&[pair[0]]), false).unwrap(),
                    reserve_legacy(temp.path(), &names(&[pair[1]]), false).unwrap()
                );
                assert!(matches!(
                    acquire_legacy(temp.path(), &names(&[pair[1]]), false),
                    Err(Error::Busy)
                ));
                drop(first);
                let both = acquire_legacy(temp.path(), &names(&pair), false).unwrap();
                assert_eq!(both.keys().len(), 1);
                for name in pair {
                    assert_eq!(
                        both.validate_member(&temp.path().join(name)).unwrap(),
                        both.parent().join(name)
                    );
                }
            } else {
                let second = acquire_legacy(temp.path(), &names(&[pair[1]]), false).unwrap();
                assert_ne!(first.keys(), second.keys());
                assert_ne!(
                    reserve_legacy(temp.path(), &names(&[pair[0]]), false).unwrap(),
                    reserve_legacy(temp.path(), &names(&[pair[1]]), false).unwrap()
                );
            }
        }
    }

    #[test]
    fn reservation_keys_exist_without_output_or_an_exclusive_lease() {
        let temp = tempfile::tempdir().unwrap();
        let members = names(&["planned.md", "planned.llm.md"]);
        let keys = reserve_legacy(temp.path(), &members, false).unwrap();
        assert_eq!(keys.len(), 2);
        assert!(
            members
                .iter()
                .all(|member| !temp.path().join(member).exists())
        );
        let held = acquire_legacy(temp.path(), &members, false).unwrap();
        assert_eq!(keys, held.keys());
        assert_eq!(reserve_legacy(temp.path(), &members, false).unwrap(), keys);
        assert!(matches!(
            acquire_legacy(temp.path(), &members, false),
            Err(Error::Busy)
        ));
        drop(held);
        assert_eq!(
            acquire_legacy(temp.path(), &members, false).unwrap().keys(),
            keys
        );
    }

    #[test]
    fn killed_process_releases_the_same_stable_member_inode() {
        let temp = tempfile::tempdir().unwrap();
        let ready = temp.path().join("ready");
        let reservation = reserve_legacy(temp.path(), &names(&["held.md"]), false).unwrap();
        let mut child = ChildGuard(
            Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "output_claims::leases::tests::child_holds_member",
                    "--ignored",
                    "--nocapture",
                ])
                .env("MARKITAI_TEST_MEMBER_PARENT", temp.path())
                .env("MARKITAI_TEST_MEMBER_READY", &ready)
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::piped())
                .spawn()
                .unwrap(),
        );
        let deadline = Instant::now() + Duration::from_secs(10);
        while !ready.exists() {
            if let Some(status) = child.0.try_wait().unwrap() {
                panic!("lease helper exited before readiness: {status}");
            }
            if Instant::now() >= deadline {
                panic!("lease helper did not become ready");
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        let before = platform::status(&lock_path(temp.path(), "held.md"))
            .unwrap()
            .id();
        assert_eq!(
            reserve_legacy(temp.path(), &names(&["held.md"]), false).unwrap(),
            reservation
        );
        let busy = acquire_legacy(temp.path(), &names(&["held.md"]), false);
        let independent = acquire_legacy(temp.path(), &names(&["other.md"]), false);
        child.0.kill().unwrap();
        child.0.wait().unwrap();
        assert!(matches!(busy, Err(Error::Busy)));
        assert!(independent.is_ok());
        // Unix releases a killed owner's lock with the process; Windows does
        // so shortly afterwards (LockFileEx), so the retry is bounded.
        let deadline = Instant::now() + Duration::from_secs(10);
        let reacquired = loop {
            match acquire_legacy(temp.path(), &names(&["held.md"]), false) {
                Err(Error::Busy) if Instant::now() < deadline => {
                    std::thread::sleep(Duration::from_millis(20));
                }
                result => break result.unwrap(),
            }
        };
        assert_eq!(reacquired.keys(), reservation);
        assert_eq!(
            platform::status(&lock_path(temp.path(), "held.md"))
                .unwrap()
                .id(),
            before
        );
    }

    /// A directory junction, which Windows creates without privilege.
    #[cfg(windows)]
    fn junction(link: &Path, target: &Path) {
        let created = Command::new("cmd")
            .args(["/d", "/c", "mklink", "/J"])
            .arg(link)
            .arg(target)
            .stdout(Stdio::null())
            .status()
            .unwrap();
        assert!(created.success(), "mklink /J failed");
    }

    #[cfg(windows)]
    #[test]
    fn windows_case_verbatim_and_short_spellings_name_one_claim() {
        let temp = tempfile::tempdir().unwrap();
        let held = acquire_legacy(temp.path(), &names(&["Note.md"]), false).unwrap();
        assert_eq!(held.parent(), platform::canonicalize(temp.path()).unwrap());
        for alias in ["NOTE.MD", "note.md"] {
            assert!(matches!(
                acquire_legacy(temp.path(), &names(&[alias]), false),
                Err(Error::Busy)
            ));
            assert_eq!(
                reserve_legacy(temp.path(), &names(&[alias]), false).unwrap(),
                held.keys()
            );
        }
        // The verbatim, upper-case and (on runners) 8.3 spellings of the parent.
        let verbatim = fs::canonicalize(temp.path()).unwrap();
        assert!(verbatim.to_str().unwrap().starts_with(r"\\?\"));
        let upper = PathBuf::from(temp.path().to_str().unwrap().to_uppercase());
        for parent in [&verbatim, &upper] {
            assert!(matches!(
                acquire_legacy(parent, &names(&["Note.md"]), false),
                Err(Error::Busy)
            ));
        }
        drop(held);
        let lease = acquire_legacy(&verbatim, &names(&["Note.md"]), false).unwrap();
        assert_eq!(lease.parent(), platform::canonicalize(temp.path()).unwrap());
        // Another spelling of the parent validates the claimed member name.
        assert_eq!(
            lease.validate_member(&upper.join("Note.md")).unwrap(),
            lease.parent().join("Note.md")
        );
    }

    #[cfg(windows)]
    #[test]
    fn windows_junction_parents_obey_the_symlink_policy() {
        let temp = tempfile::tempdir().unwrap();
        let target = temp.path().join("target");
        fs::create_dir(&target).unwrap();
        let link = temp.path().join("link");
        junction(&link, &target);
        prepare_output_ancestors([link.join("child").as_path()], false).unwrap();
        assert!(target.join("child").is_dir());
        let lease = acquire_legacy(&link, &names(&["a.md"]), false).unwrap();
        assert_eq!(lease.parent(), platform::canonicalize(&target).unwrap());
        assert!(matches!(
            acquire_legacy(&target, &names(&["a.md"]), false),
            Err(Error::Busy)
        ));
        // A junction as the claim metadata directory is never admitted.
        drop(lease);
        let other = temp.path().join("other");
        fs::create_dir(&other).unwrap();
        let elsewhere = tempfile::tempdir().unwrap();
        junction(&other.join(".markitai"), elsewhere.path());
        assert!(acquire_legacy(&other, &names(&["a.md"]), true).is_err());
        assert_eq!(fs::read_dir(elsewhere.path()).unwrap().count(), 0);
    }

    #[test]
    #[ignore = "subprocess helper invoked by killed_process_releases_the_same_stable_member_inode"]
    fn child_holds_member() {
        let Some(parent) = std::env::var_os("MARKITAI_TEST_MEMBER_PARENT") else {
            return;
        };
        let ready = std::env::var_os("MARKITAI_TEST_MEMBER_READY").unwrap();
        let _lease = acquire_legacy(Path::new(&parent), &names(&["held.md"]), false).unwrap();
        fs::write(ready, b"ready").unwrap();
        loop {
            std::thread::sleep(Duration::from_secs(1));
        }
    }

    #[cfg(target_os = "linux")]
    use crate::file_lock_test as fork_lock_test;

    #[cfg(target_os = "linux")]
    mod inherited_lock_tests {
        use super::*;
        #[test]
        fn member_family_releases_before_inherited_child_exits() {
            let root = tempfile::tempdir().unwrap();
            let members = vec!["a.md".to_owned(), "a.llm.md".to_owned()];
            let owner = acquire_legacy(root.path(), &members, false).unwrap();
            assert!(matches!(
                acquire_legacy(root.path(), &members, false),
                Err(Error::Busy)
            ));
            // A reservation lookup must not release another active claim.
            reserve_legacy(root.path(), &members, false).unwrap();
            assert!(matches!(
                acquire_legacy(root.path(), &members, false),
                Err(Error::Busy)
            ));
            let mut child = fork_lock_test::InheritedChild::start();
            drop(owner);
            let reopened = acquire_legacy(root.path(), &members, false);
            child.finish();
            assert!(reopened.is_ok(), "member locks outlived their owner");
        }
        #[test]
        fn partial_family_acquisition_releases_only_acquired_members() {
            let root = tempfile::tempdir().unwrap();
            let second = vec!["b.md".to_owned()];
            let blocker = acquire_legacy(root.path(), &second, false).unwrap();
            let mut prepared =
                PreparedMembers::open(root.path(), &["a.md".into(), "b.md".into()], false).unwrap();
            prepared.files[0].acquire().unwrap();
            let mut child = fork_lock_test::InheritedChild::start();
            assert!(matches!(prepared.files[1].acquire(), Err(Error::Busy)));
            drop(prepared);
            let first = acquire_legacy(root.path(), &["a.md".into()], false);
            let second_still_busy = matches!(
                acquire_legacy(root.path(), &second, false),
                Err(Error::Busy)
            );
            child.finish();
            assert!(first.is_ok(), "failed acquisition pinned the first member");
            assert!(
                second_still_busy,
                "failed acquisition released someone else's member"
            );
            drop(blocker);
            acquire_legacy(root.path(), &second, false).unwrap();
        }
    }
}
