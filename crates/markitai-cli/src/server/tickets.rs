//! Single-use download tickets. A browser saves a large file by navigating to
//! it, and a navigation cannot carry the `Authorization` header, so an
//! authenticated client first asks for a ticket: a random value that admits
//! exactly one GET of exactly one download path within a minute. The ticket
//! rides in the URL instead of the service token; once used or expired it is
//! worthless, so a URL kept in the browser's download list or history grants
//! nothing. Only the SHA-256 of a ticket is held.
use super::{
    State,
    security::{Principal, TicketGeneration},
    types::{ApiError, ApiResult},
};
use axum::{
    Json,
    extract::{FromRequest, Request, State as ExtractState},
    http::StatusCode,
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

/// How long a ticket stays valid after it is issued.
pub(super) const LIFETIME: Duration = Duration::from_secs(60);
/// Outstanding tickets at most; expired ones are dropped before counting.
const CAPACITY: usize = 64;
/// Outstanding tickets at most for any single user token, so one user cannot
/// starve the admin or other users.
const USER_CAPACITY: usize = 16;
/// Outstanding tickets at most across all non-admin users combined, keeping
/// headroom reserved for the admin.
const USER_POOL_CAPACITY: usize = CAPACITY - USER_CAPACITY;
const MAX_PATH: usize = 4096;
/// A request body at most: one path of `MAX_PATH` bytes, with room for JSON.
const MAX_BODY: usize = 2 * MAX_PATH;

#[derive(Default)]
struct TicketState {
    generation: u64,
    entries: HashMap<[u8; 32], (String, Instant, Principal)>,
}

/// Each ticket's path, expiry and the caller it was issued to, serialized
/// against credential rotation via a monotonic generation counter.
#[derive(Default)]
pub(super) struct Tickets(Mutex<TicketState>);

fn digest(ticket: &str) -> [u8; 32] {
    Sha256::digest(ticket.as_bytes()).into()
}

/// Whether `path` is one of the download routes a ticket may name: a job's
/// file, a job's archive, an item's archive, an item's original (its bytes,
/// or the HTML page a sandboxed frame shows) or the history archive. Paths
/// are compared as sent, so they must be the exact encoded form the browser
/// will request.
pub(super) fn downloadable(path: &str) -> bool {
    if path.len() > MAX_PATH
        || !path.is_ascii()
        || path.contains(['?', '#', '\\'])
        || path
            .bytes()
            .any(|byte| byte.is_ascii_control() || byte == b' ')
    {
        return false;
    }
    if path == "/api/history/archive" {
        return true;
    }
    let Some(rest) = path.strip_prefix("/api/jobs/") else {
        return false;
    };
    let Some((job, rest)) = rest.split_once('/') else {
        return false;
    };
    if job.is_empty() || job == "." || job == ".." {
        return false;
    }
    if rest == "archive" {
        return true;
    }
    if let Some(rest) = rest.strip_prefix("items/") {
        let item = ["/original/file", "/original/view", "/archive"]
            .iter()
            .find_map(|suffix| rest.strip_suffix(suffix));
        return item.is_some_and(|item| {
            !item.is_empty() && !item.contains('/') && item != "." && item != ".."
        });
    }
    let Some(relpath) = rest.strip_prefix("files/") else {
        return false;
    };
    !relpath.is_empty()
        && relpath
            .split('/')
            .all(|segment| !segment.is_empty() && segment != "." && segment != "..")
}

impl Tickets {
    pub(super) fn generation(&self) -> u64 {
        self.0.lock().unwrap().generation
    }

    /// Issue a ticket for `path` to `issuer`, or refuse when too many are
    /// outstanding.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) fn issue(&self, path: &str, issuer: Principal, now: Instant) -> ApiResult<String> {
        self.issue_checked(path, issuer, None, now)
    }

    /// Issue a ticket atomically verifying that no credential rotation or
    /// revocation occurred since `expected_generation`.
    pub(super) fn issue_checked(
        &self,
        path: &str,
        issuer: Principal,
        expected_generation: Option<u64>,
        now: Instant,
    ) -> ApiResult<String> {
        let mut state = self.0.lock().unwrap();
        if let Some(expected) = expected_generation
            && state.generation != expected
        {
            return Err(ApiError::new(
                401,
                "token_required",
                "authentication credentials changed; sign in again",
            ));
        }
        let tickets = &mut state.entries;
        tickets.retain(|_, (_, expires, _)| *expires > now);
        if let Some(id) = issuer.user() {
            let own = tickets
                .values()
                .filter(|(_, _, holder)| holder.user() == Some(id))
                .count();
            let all_users = tickets
                .values()
                .filter(|(_, _, holder)| holder.user().is_some())
                .count();
            if own >= USER_CAPACITY || all_users >= USER_POOL_CAPACITY {
                return Err(ApiError::new(
                    429,
                    "too_many_tickets",
                    "too many download tickets are outstanding; use or let them expire first",
                ));
            }
        }
        if tickets.len() >= CAPACITY {
            return Err(ApiError::new(
                429,
                "too_many_tickets",
                "too many download tickets are outstanding; use or let them expire first",
            ));
        }
        let ticket = format!(
            "{}{}",
            uuid::Uuid::new_v4().simple(),
            uuid::Uuid::new_v4().simple()
        );
        tickets.insert(digest(&ticket), (path.to_owned(), now + LIFETIME, issuer));
        Ok(ticket)
    }

    /// Revoke every outstanding ticket (the access token was replaced).
    pub(super) fn clear(&self) {
        let mut state = self.0.lock().unwrap();
        state.generation = state.generation.wrapping_add(1);
        state.entries.clear();
    }

    /// Revoke the outstanding tickets of the user token `id` (it was revoked).
    pub(super) fn revoke_user(&self, id: &str) {
        let mut state = self.0.lock().unwrap();
        state.generation = state.generation.wrapping_add(1);
        state
            .entries
            .retain(|_, (_, _, issuer)| issuer.user() != Some(id));
    }

    /// Spend a ticket on a GET of `path`; the caller it was issued to, if it
    /// is valid. A ticket presented for another path is spent as well: it
    /// was disclosed, so it must not stay usable.
    pub(super) fn redeem(&self, ticket: &str, path: &str, now: Instant) -> Option<Principal> {
        let (issued, expires, issuer) = self.0.lock().unwrap().entries.remove(&digest(ticket))?;
        (expires > now && issued == path).then_some(issuer)
    }
}

/// `POST /api/download-tickets` with `{"path": "/api/jobs/…/archive"}`.
pub(super) async fn issue(
    ExtractState(state): ExtractState<Arc<State>>,
    request: Request,
) -> ApiResult<(StatusCode, Json<Value>)> {
    let invalid = || {
        ApiError::new(
            422,
            "invalid_ticket_path",
            "a download ticket needs a JSON body {\"path\": …} naming a job file, a job archive, an item's archive or original, or the history archive",
        )
    };
    let issuer = request
        .extensions()
        .get::<Principal>()
        .cloned()
        .unwrap_or(Principal::Anonymous);
    let ticket_generation = request.extensions().get::<TicketGeneration>().map(|g| g.0);
    // The service's body limit admits uploads; this body names one path.
    let (parts, body) = request.into_parts();
    let bytes = axum::body::to_bytes(body, MAX_BODY).await.map_err(|_| {
        ApiError::new(
            413,
            "request_too_large",
            "a download ticket request exceeds 8 KiB",
        )
    })?;
    let Json(body) = Json::<Value>::from_request(Request::from_parts(parts, bytes.into()), &())
        .await
        .map_err(|_| invalid())?;
    let object = body.as_object().ok_or_else(invalid)?;
    if object.keys().any(|key| key != "path") {
        return Err(invalid());
    }
    let path = object
        .get("path")
        .and_then(Value::as_str)
        .filter(|path| downloadable(path))
        .ok_or_else(invalid)?;
    // A user may name only its own jobs.
    if issuer.user().is_some()
        && let Some(job) = path
            .strip_prefix("/api/jobs/")
            .and_then(|rest| rest.split('/').next())
    {
        issuer.job(&state, job)?;
    }
    let ticket = state
        .tickets
        .issue_checked(path, issuer, ticket_generation, Instant::now())?;
    Ok((
        StatusCode::CREATED,
        Json(
            json!({"ticket":ticket,"url":format!("{path}?ticket={ticket}"),"expires_in":LIFETIME.as_secs()}),
        ),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_download_routes_can_be_named() {
        for path in [
            "/api/history/archive",
            "/api/jobs/0123456789ab/archive",
            "/api/jobs/0123456789ab/files/notes.md",
            "/api/jobs/0123456789ab/files/assets/a%20b.png",
            "/api/jobs/0123456789ab/items/i1/original/file",
            "/api/jobs/0123456789ab/items/i1/original/view",
            "/api/jobs/0123456789ab/items/i1/archive",
            "/api/jobs/0123456789ab/items/a%20b/archive",
        ] {
            assert!(downloadable(path), "{path}");
        }
        for path in [
            "/api/settings/llm",
            "/api/settings/llm/providers/x/credentials",
            "/api/jobs/0123456789ab",
            "/api/jobs/0123456789ab/events",
            "/api/jobs/0123456789ab/files/",
            "/api/jobs/0123456789ab/files/../meta.json",
            "/api/jobs/0123456789ab/files/a//b",
            "/api/jobs/0123456789ab/files/a?token=x",
            "/api/jobs/0123456789ab/archive#x",
            "/api/jobs//archive",
            "/api/jobs/../archive",
            "/api/history",
            "/api/history/archive/",
            "/jobs",
            "/api/jobs/x/files/a b",
            "/api/jobs/x/files/naïve.md",
            "/api/jobs/0123456789ab/items/i1/original",
            "/api/jobs/0123456789ab/items/i1/original/pages/1",
            "/api/jobs/0123456789ab/items/i1/result",
            "/api/jobs/0123456789ab/items//original/file",
            "/api/jobs/0123456789ab/items/../original/file",
            "/api/jobs/0123456789ab/items/a/b/original/file",
            "/api/jobs/0123456789ab/items/i1/original/file/",
            "/api/jobs/0123456789ab/items//archive",
            "/api/jobs/0123456789ab/items/./archive",
            "/api/jobs/0123456789ab/items/../archive",
            "/api/jobs/0123456789ab/items/a/b/archive",
            "/api/jobs/0123456789ab/items/i1/archive/",
            "/api/jobs/0123456789ab/items/i1/archive?x=1",
            "/api/jobs/0123456789ab/items//original/view",
            "/api/jobs/0123456789ab/items/../original/view",
            "/api/jobs/0123456789ab/items/a/b/original/view",
            "/api/jobs/0123456789ab/items/i1/original/view/",
            "/api/jobs/0123456789ab/items/i1/original/views",
            "/api/jobs/0123456789ab/items/i1",
            "/api/jobs/0123456789ab/items/archive",
            "/api/access-token/regenerate",
        ] {
            assert!(!downloadable(path), "{path}");
        }
        assert!(!downloadable(&format!(
            "/api/jobs/x/files/{}",
            "a".repeat(MAX_PATH)
        )));
    }

    #[test]
    fn a_ticket_admits_one_request_for_its_path_until_it_expires() {
        let tickets = Tickets::default();
        let now = Instant::now();
        let path = "/api/jobs/0123456789ab/archive";
        let ticket = tickets.issue(path, Principal::Admin, now).unwrap();
        assert_eq!(ticket.len(), 64);
        assert!(ticket.bytes().all(|byte| byte.is_ascii_hexdigit()));
        assert_eq!(tickets.redeem(&ticket, path, now), Some(Principal::Admin));
        assert!(tickets.redeem(&ticket, path, now).is_none(), "single use");

        // Presented for another path, the ticket is spent and refused.
        let ticket = tickets.issue(path, Principal::Admin, now).unwrap();
        assert!(
            tickets
                .redeem(&ticket, "/api/history/archive", now)
                .is_none()
        );
        assert!(tickets.redeem(&ticket, path, now).is_none());

        let ticket = tickets.issue(path, Principal::Admin, now).unwrap();
        assert!(tickets.redeem(&ticket, path, now + LIFETIME).is_none());
        assert!(tickets.redeem("not-issued", path, now).is_none());
        // Only the digest is held.
        assert!(
            !tickets
                .0
                .lock()
                .unwrap()
                .entries
                .keys()
                .any(|key| key.as_slice() == ticket.as_bytes())
        );
    }

    #[test]
    fn clearing_revokes_every_outstanding_ticket() {
        let tickets = Tickets::default();
        let now = Instant::now();
        let path = "/api/jobs/0123456789ab/items/i1/archive";
        let ticket = tickets.issue(path, Principal::Admin, now).unwrap();
        tickets.clear();
        assert!(tickets.redeem(&ticket, path, now).is_none());
        let ticket = tickets.issue(path, Principal::Admin, now).unwrap();
        assert_eq!(tickets.redeem(&ticket, path, now), Some(Principal::Admin));
    }

    #[test]
    fn a_ticket_carries_its_issuer_and_revoking_a_user_spends_only_its_tickets() {
        let tickets = Tickets::default();
        let now = Instant::now();
        let path = "/api/jobs/0123456789ab/archive";
        let user = |id: &str| Principal::User {
            id: id.into(),
            label: "Laptop".into(),
        };
        let first = tickets.issue(path, user("u_000000000001"), now).unwrap();
        let second = tickets.issue(path, user("u_000000000002"), now).unwrap();
        let admin = tickets.issue(path, Principal::Admin, now).unwrap();
        tickets.revoke_user("u_000000000001");
        assert!(tickets.redeem(&first, path, now).is_none());
        assert_eq!(
            tickets.redeem(&second, path, now),
            Some(user("u_000000000002"))
        );
        assert_eq!(tickets.redeem(&admin, path, now), Some(Principal::Admin));
    }

    #[test]
    fn outstanding_tickets_are_bounded_and_expired_ones_free_room() {
        let tickets = Tickets::default();
        let now = Instant::now();
        for _ in 0..CAPACITY {
            tickets
                .issue("/api/history/archive", Principal::Admin, now)
                .unwrap();
        }
        let refused = tickets
            .issue("/api/history/archive", Principal::Admin, now)
            .unwrap_err();
        assert_eq!(refused.status.as_u16(), 429);
        assert!(
            tickets
                .issue(
                    "/api/history/archive",
                    Principal::Admin,
                    now + LIFETIME + Duration::from_secs(1)
                )
                .is_ok()
        );
    }

    #[test]
    fn per_user_cap_prevents_one_user_or_all_users_from_starving_admin() {
        let tickets = Tickets::default();
        let now = Instant::now();
        let path = "/api/jobs/0123456789ab/archive";
        let user = |id: &str| Principal::User {
            id: id.into(),
            label: "Client".into(),
        };
        for _ in 0..USER_CAPACITY {
            tickets.issue(path, user("u_1"), now).unwrap();
        }
        // User 1 hits per-user cap.
        let err = tickets.issue(path, user("u_1"), now).unwrap_err();
        assert_eq!(err.status.as_u16(), 429);
        // Another user and admin still succeed.
        for _ in 0..USER_CAPACITY {
            tickets.issue(path, user("u_2"), now).unwrap();
        }
        for _ in 0..USER_CAPACITY {
            tickets.issue(path, user("u_3"), now).unwrap();
        }
        // Combined user pool (48) is now full; user 4 is capped, but admin keeps headroom.
        assert_eq!(
            tickets
                .issue(path, user("u_4"), now)
                .unwrap_err()
                .status
                .as_u16(),
            429
        );
        for _ in 0..(CAPACITY - USER_POOL_CAPACITY) {
            tickets.issue(path, Principal::Admin, now).unwrap();
        }
    }

    #[test]
    fn issue_checked_rejects_stale_generation_after_revocation_or_rotation() {
        let tickets = Tickets::default();
        let now = Instant::now();
        let path = "/api/jobs/0123456789ab/archive";
        let gen0 = tickets.generation();
        tickets.revoke_user("u_1");
        let err = tickets
            .issue_checked(path, Principal::Admin, Some(gen0), now)
            .unwrap_err();
        assert_eq!(err.status.as_u16(), 401);
        let gen1 = tickets.generation();
        assert!(
            tickets
                .issue_checked(path, Principal::Admin, Some(gen1), now)
                .is_ok()
        );
        tickets.clear();
        assert_eq!(
            tickets
                .issue_checked(path, Principal::Admin, Some(gen1), now)
                .unwrap_err()
                .status
                .as_u16(),
            401
        );
    }
}
