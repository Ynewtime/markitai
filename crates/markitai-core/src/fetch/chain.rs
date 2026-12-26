//! `auto` as an ordered list of attempts ([`super::policy::order`]).
//!
//! The local steps keep the rules the static-then-browser path always had:
//! a page that needs JavaScript, a challenge, a verification page or an empty
//! page goes on to the browser; a script-rendered shell keeps its static text
//! when nothing better comes; any other static failure (an HTTP status, a
//! transport error) ends the local steps. Remote steps run only when consent
//! and the target allow them, and only for a failure a remote service could
//! repair: never after a 404 or 410, or a configuration or input error.
//! A remote reading that is the site's refusal (a verification or login page,
//! a challenge, a refusal status) is that service failing: the next one is
//! tried, and when none reads the page the failure says once what works.

use super::policy::Step;
use super::remote::Service;
use super::{
    CHALLENGE_PAGE, FetchOutcome, JS_REQUIRED, JS_SHELL, NO_BROWSER_FOR_JAVASCRIPT, NO_CONTENT,
    browser_quality_failure, needs_javascript, sites,
};
use crate::{Error, Result};

/// What a remote step may do once it is reached.
pub(super) enum Readiness {
    Ready,
    /// This service cannot run (Cloudflare without credentials).
    SkipService,
    /// No remote service may run for this URL: no consent (silently), or a
    /// target that may not leave the machine (with the reason).
    SkipAll(Option<String>),
}

pub(super) struct Attempts<'a> {
    pub static_fetch: &'a mut dyn FnMut() -> Result<FetchOutcome>,
    pub browser_ready: &'a dyn Fn() -> bool,
    /// Strategy name recorded for `Step::Browser` (`"playwright"` or `"attach"`).
    pub browser_strategy: &'static str,
    /// Renders with the local browser; the flag says the static page asked
    /// for JavaScript in its own text (a route worth learning).
    pub render: &'a mut dyn FnMut(bool) -> Result<FetchOutcome>,
    pub remote_ready: &'a mut dyn FnMut(Service) -> Readiness,
    pub remote: &'a mut dyn FnMut(Service) -> Result<FetchOutcome>,
    /// What works instead for this page ([`sites::what_works`]), said when a
    /// remote service was turned away and no other failure says it already.
    pub what_works: String,
}

const JS_SHELL_ATTEMPT_REASON: &str = "Page requires JavaScript rendering (empty shell)";
const NO_BROWSER_ATTEMPT_REASON: &str = "No local browser available";

const NO_BROWSER_FOR_ROUTE: &str = "No local browser (Chrome or Chromium) was found for a strategy order that needs one; install one or set MARKITAI_BROWSER_EXECUTABLE (see 'markitai doctor')";
pub(super) const NO_BROWSER_FOR_REFUSAL: &str = "no local headless browser was available to retry this page (install one with 'markitai doctor --fix')";

fn is_shell(outcome: &FetchOutcome) -> bool {
    matches!(&outcome.content, super::FetchContent::Document(document)
        if document.warnings.iter().any(|warning| warning == JS_SHELL))
}

/// Whether a remote service could read a page that failed this way.
fn remote_may_help(error: &Error) -> bool {
    match error {
        Error::Fetch(message) => {
            !(message.starts_with("HTTP 404 ")
                || message.starts_with("HTTP 410 ")
                || message.starts_with(
                    "The server returned an HTTP success response containing a 404 error page.",
                )
                || message.starts_with(
                    "The server returned an HTTP success response containing a 410 error page.",
                )
                || message.starts_with("Invalid text response."))
        }
        Error::Conversion(message) => message == NO_CONTENT,
        _ => false,
    }
}

/// A failure of `auto` that a remote reader was not allowed to try: a
/// verification page, or any failure a remote service could repair, says how
/// to allow one (`fetch.remote_consent: always`).
pub(super) fn with_opt_in(error: Error) -> Error {
    if shown_instead(&error.to_string()) || remote_may_help(&error) {
        appended(error, sites::REMOTE_READERS)
    } else {
        error
    }
}

/// A failure of `auto` whose remote steps were left out for a user token's
/// job, saying so when a remote service could have read the page.
pub(super) fn remote_skipped(error: Error) -> Error {
    if remote_may_help(&error) {
        appended(error, super::REMOTE_FALLBACK_SKIPPED)
    } else {
        error
    }
}

fn appended(error: Error, text: &str) -> Error {
    match error {
        Error::Fetch(message) => Error::Fetch(format!("{message}; {text}")),
        Error::Conversion(message) => Error::Conversion(format!("{message}; {text}")),
        other => other,
    }
}

#[cfg(test)]
pub(super) fn run(steps: &[Step], attempts: Attempts<'_>) -> Result<FetchOutcome> {
    let trace = super::Trace::default();
    run_traced(steps, attempts, &trace)
}

pub(super) fn run_traced(
    steps: &[Step],
    attempts: Attempts<'_>,
    trace: &super::Trace,
) -> Result<FetchOutcome> {
    // The local failure to report, and the static text of a shell to keep.
    let mut failure: Option<Error> = None;
    let mut kept: Option<FetchOutcome> = None;
    let mut shell_trace_len: Option<usize> = None;
    let mut javascript_said = false;
    let mut local_over = false;
    let mut remote_blocked = false;
    let mut remote_skipped = false;
    let mut browser_missing = false;
    let mut browser_failed: Option<String> = None;
    let mut remote_failures: Vec<String> = Vec::new();
    for step in steps {
        match *step {
            Step::Static => {
                if local_over {
                    continue;
                }
                let before = trace.len();
                match (attempts.static_fetch)() {
                    Ok(outcome) if is_shell(&outcome) => {
                        if trace.len() == before {
                            trace.record_failed("static", JS_SHELL_ATTEMPT_REASON);
                        }
                        shell_trace_len = Some(trace.len());
                        kept = Some(outcome);
                    }
                    Ok(outcome) => {
                        if trace.len() == before {
                            let step = if outcome.cache_hit {
                                super::outcome_strategy(&outcome).unwrap_or("static")
                            } else {
                                "static"
                            };
                            trace.record_ok(step);
                        }
                        return Ok(outcome);
                    }
                    Err(error) if browser_quality_failure(&error) => {
                        if trace.len() == before {
                            trace.record_error("static", &error);
                        }
                        javascript_said =
                            matches!(&error, Error::Fetch(reason) if reason == JS_REQUIRED);
                        failure.get_or_insert(error);
                    }
                    Err(error) => {
                        if trace.len() == before {
                            trace.record_error("static", &error);
                        }
                        remote_blocked |= !remote_may_help(&error);
                        failure.get_or_insert(error);
                        local_over = true;
                    }
                }
            }
            Step::Browser => {
                if local_over {
                    continue;
                }
                if !(attempts.browser_ready)() {
                    browser_missing = true;
                    trace.record_failed_code(
                        attempts.browser_strategy,
                        "browser_unavailable",
                        NO_BROWSER_ATTEMPT_REASON,
                    );
                    continue;
                }
                let before = trace.len();
                match (attempts.render)(javascript_said) {
                    Ok(outcome) => {
                        if trace.len() == before {
                            trace.record_ok(
                                super::outcome_strategy(&outcome)
                                    .unwrap_or(attempts.browser_strategy),
                            );
                        }
                        return Ok(outcome);
                    }
                    Err(Error::Fetch(after)) => {
                        if trace.len() == before {
                            trace.record_failed(attempts.browser_strategy, &after);
                        }
                        remote_blocked |= !remote_may_help(&Error::Fetch(after.clone()));
                        if kept.is_none() {
                            // A site's verification page is what the reader
                            // needs to hear about, not only that the browser
                            // then failed in its own way.
                            failure = Some(match failure.take() {
                                Some(Error::Fetch(before))
                                    if sites::refusal_page(&before)
                                        && !sites::refusal_page(&after)
                                        && !after.starts_with("HTTP ") =>
                                {
                                    Error::Fetch(format!(
                                        "{before}; the local browser failed as well ({after})"
                                    ))
                                }
                                _ => Error::Fetch(after.clone()),
                            });
                        }
                        browser_failed = Some(after);
                    }
                    // Configuration and input errors are not swallowed.
                    Err(error) => {
                        if trace.len() == before {
                            trace.record_error(attempts.browser_strategy, &error);
                        }
                        return Err(error);
                    }
                }
            }
            Step::Remote(service) => {
                if remote_blocked || remote_skipped {
                    continue;
                }
                match (attempts.remote_ready)(service) {
                    Readiness::Ready => {}
                    Readiness::SkipService => continue,
                    Readiness::SkipAll(reason) => {
                        remote_skipped = true;
                        remote_failures.extend(reason);
                        continue;
                    }
                }
                match (attempts.remote)(service) {
                    Ok(mut outcome) => {
                        trace.record_ok(service.name());
                        // What the browser was shown in place of the page
                        // is kept neither as a copy nor as a screenshot.
                        if let Some(Error::Fetch(refusal)) = &failure
                            && shown_instead(refusal)
                        {
                            outcome
                                .content
                                .warnings_mut()
                                .push(sites::read_past_notice(refusal, reader(service)));
                        }
                        return Ok(outcome);
                    }
                    Err(error) => {
                        trace.record_error(service.name(), &error);
                        remote_failures.push(error.to_string());
                    }
                }
            }
        }
    }
    if let Some(mut outcome) = kept {
        // Record falling back to the kept static shell when later steps ran and failed;
        // if no later step ran at all, promote the single static attempt to ok (partial_text).
        if shell_trace_len.is_some_and(|len| trace.len() > len) {
            trace.record_ok_code("static", "partial_text");
        } else {
            trace.promote_last_to_ok_code("static", "partial_text");
        }
        let warnings = outcome.content.warnings_mut();
        if let Some(reason) = browser_failed {
            warnings.push(format!(
                "Browser rendering failed ({reason}); the static text was kept."
            ));
        }
        if !remote_failures.is_empty() {
            warnings.push(format!(
                "Remote extraction failed ({}); the static text was kept.",
                remote_failures.join("; ")
            ));
        }
        return Ok(outcome);
    }
    let turned_away = remote_failures
        .iter()
        .any(|failure| sites::refused_reading(failure));
    let error = match failure {
        Some(error) if browser_missing && needs_javascript(&error) => {
            Error::Fetch(NO_BROWSER_FOR_JAVASCRIPT.into())
        }
        Some(error) if browser_missing && browser_quality_failure(&error) => {
            appended(error, NO_BROWSER_FOR_REFUSAL)
        }
        Some(error) => error,
        // The site's refusal leads, then every service tried and why.
        None if turned_away && !attempts.what_works.is_empty() => {
            return Err(Error::Fetch(format!(
                "{}; the remote services tried failed ({})",
                capitalized(&attempts.what_works),
                remote_failures.join("; ")
            )));
        }
        None if !remote_failures.is_empty() => {
            return Err(Error::Fetch(format!(
                "No strategy could read the page: {}",
                remote_failures.join("; ")
            )));
        }
        None if browser_missing => Error::Fetch(NO_BROWSER_FOR_ROUTE.into()),
        None => Error::Fetch(
            "No fetch strategy could run for this URL; check fetch.policy.strategy_priority and fetch.domain_profiles".into(),
        ),
    };
    if remote_failures.is_empty() {
        return Err(error);
    }
    let error = appended(
        error,
        &format!(
            "remote services failed as well ({})",
            remote_failures.join("; ")
        ),
    );
    if turned_away && !attempts.what_works.is_empty() && !sites::says_what_works(&error.to_string())
    {
        return Err(appended(error, &attempts.what_works));
    }
    Err(error)
}

/// Whether a local failure is a page shown instead of the content: a site's
/// verification or login page, or a bot challenge.
fn shown_instead(message: &str) -> bool {
    sites::refusal_page(message) || message.starts_with(CHALLENGE_PAGE)
}

/// A remote service as the reader knows it.
fn reader(service: Service) -> &'static str {
    match service {
        Service::Defuddle => "defuddle.md",
        Service::Jina => "Jina Reader",
        Service::Cloudflare => "Cloudflare Browser Rendering",
    }
}

fn capitalized(text: &str) -> String {
    let mut chars = text.chars();
    match chars.next() {
        Some(first) => first.to_uppercase().chain(chars).collect(),
        None => String::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Document;
    use crate::fetch::FetchContent;
    use std::cell::{Cell, RefCell};

    fn page(markdown: &str) -> FetchOutcome {
        FetchOutcome {
            content: FetchContent::Document(Document {
                markdown: markdown.into(),
                ..Default::default()
            }),
            original_attachments: Default::default(),
            cache_hit: false,
            screenshots: Vec::new(),
            html: None,
            html_url: None,
            pdf: None,
            view: None,
            authenticated: false,
            strategy_chain: Vec::new(),
            strategy_attempts: Vec::new(),
        }
    }

    fn shell() -> FetchOutcome {
        let mut outcome = page("# Shell");
        outcome.content.warnings_mut().push(JS_SHELL.into());
        outcome
    }

    fn text(outcome: &FetchOutcome) -> &str {
        match &outcome.content {
            FetchContent::Document(document) => &document.markdown,
            FetchContent::Pdf(_) => panic!("not a document"),
        }
    }

    const DEFAULT: [Step; 5] = [
        Step::Static,
        Step::Browser,
        Step::Remote(Service::Defuddle),
        Step::Remote(Service::Jina),
        Step::Remote(Service::Cloudflare),
    ];

    /// Runs `steps` with a static answer, an optional browser answer and
    /// remote answers, recording the services asked.
    struct Run {
        static_answer: RefCell<Option<Result<FetchOutcome>>>,
        browser: Option<RefCell<Option<Result<FetchOutcome>>>>,
        remote_ok: Option<Service>,
        /// A service that is shown the site's refusal page.
        turned_away: Option<Service>,
        ready: fn(Service) -> Readiness,
        asked: RefCell<Vec<Service>>,
        rendered: Cell<bool>,
    }

    impl Run {
        fn new(static_answer: Result<FetchOutcome>) -> Self {
            Self {
                static_answer: RefCell::new(Some(static_answer)),
                browser: None,
                remote_ok: None,
                turned_away: None,
                ready: |_| Readiness::Ready,
                asked: RefCell::new(Vec::new()),
                rendered: Cell::new(false),
            }
        }
        fn browser(mut self, answer: Result<FetchOutcome>) -> Self {
            self.browser = Some(RefCell::new(Some(answer)));
            self
        }
        fn remote_ok(mut self, service: Service) -> Self {
            self.remote_ok = Some(service);
            self
        }
        fn turned_away(mut self, service: Service) -> Self {
            self.turned_away = Some(service);
            self
        }
        fn ready(mut self, ready: fn(Service) -> Readiness) -> Self {
            self.ready = ready;
            self
        }
        fn go(&self, steps: &[Step]) -> Result<FetchOutcome> {
            let ready = self.ready;
            run(
                steps,
                Attempts {
                    static_fetch: &mut || {
                        self.static_answer
                            .borrow_mut()
                            .take()
                            .expect("one static request")
                    },
                    browser_ready: &|| self.browser.is_some(),
                    browser_strategy: "playwright",
                    render: &mut |_| {
                        self.rendered.set(true);
                        self.browser
                            .as_ref()
                            .expect("a browser")
                            .borrow_mut()
                            .take()
                            .expect("one render")
                    },
                    remote_ready: &mut |service| ready(service),
                    remote: &mut |service| {
                        self.asked.borrow_mut().push(service);
                        if self.remote_ok == Some(service) {
                            Ok(page(&format!("from {}", service.name())))
                        } else if self.turned_away == Some(service) {
                            Err(Error::Fetch(
                                sites::Refusal::Challenge.read_by(service.name()),
                            ))
                        } else {
                            Err(Error::Fetch(format!(
                                "HTTP 503 from the {} service",
                                service.name()
                            )))
                        }
                    },
                    what_works: sites::what_works(&zhihu()),
                },
            )
        }
    }

    fn zhihu() -> url::Url {
        url::Url::parse("https://www.zhihu.com/question/1").unwrap()
    }

    fn refused() -> Error {
        Error::Fetch("HTTP 403 for https://example.com/a: the site refused access".into())
    }

    #[test]
    fn a_refusal_skips_the_browser_and_goes_to_the_remote_services_in_order() {
        let run = Run::new(Err(refused())).remote_ok(Service::Jina);
        let outcome = run.go(&DEFAULT).unwrap();
        assert_eq!(text(&outcome), "from jina");
        assert!(!run.rendered.get());
        assert_eq!(*run.asked.borrow(), [Service::Defuddle, Service::Jina]);
    }

    #[test]
    fn a_missing_page_or_a_local_error_is_never_sent_anywhere() {
        for error in [
            Error::Fetch("HTTP 404 for https://example.com/a: gone".into()),
            Error::Fetch("HTTP 410 for https://example.com/a: gone".into()),
            Error::Unsupported("Unsupported URL content type: application/zip".into()),
        ] {
            let shown = error.to_string();
            let run = Run::new(Err(error)).remote_ok(Service::Defuddle);
            assert_eq!(run.go(&DEFAULT).err().unwrap().to_string(), shown);
            assert!(run.asked.borrow().is_empty());
        }
    }

    #[test]
    fn without_consent_the_local_answer_is_unchanged() {
        let run = Run::new(Err(refused())).ready(|_| Readiness::SkipAll(None));
        assert_eq!(
            run.go(&DEFAULT).err().unwrap().to_string(),
            refused().to_string()
        );
        assert!(run.asked.borrow().is_empty());
        // A target that may not leave the machine says why.
        let run = Run::new(Err(refused())).ready(|_| {
            Readiness::SkipAll(Some(
                "Private URLs cannot be sent to remote extraction services".into(),
            ))
        });
        let message = run.go(&DEFAULT).err().unwrap().to_string();
        assert!(message.starts_with("HTTP 403 for "), "{message}");
        assert!(message.ends_with("remote services failed as well (Private URLs cannot be sent to remote extraction services)"), "{message}");
    }

    #[test]
    fn every_failure_is_reported_with_the_local_one_first() {
        let run = Run::new(Err(refused()));
        let message = run.go(&DEFAULT).err().unwrap().to_string();
        assert_eq!(
            message,
            format!(
                "{}; remote services failed as well (HTTP 503 from the defuddle service; HTTP 503 from the jina service; HTTP 503 from the cloudflare service)",
                refused()
            )
        );
        // A service without credentials is passed over without a word.
        let run = Run::new(Err(refused())).ready(|service| match service {
            Service::Cloudflare => Readiness::SkipService,
            _ => Readiness::Ready,
        });
        let message = run.go(&DEFAULT).err().unwrap().to_string();
        assert!(!message.contains("cloudflare"), "{message}");
        assert_eq!(*run.asked.borrow(), [Service::Defuddle, Service::Jina]);
    }

    #[test]
    fn javascript_pages_try_the_browser_before_any_remote_service() {
        let needs = || Error::Fetch(JS_REQUIRED.into());
        let run = Run::new(Err(needs()))
            .browser(Ok(page("rendered")))
            .remote_ok(Service::Defuddle);
        assert_eq!(text(&run.go(&DEFAULT).unwrap()), "rendered");
        assert!(run.asked.borrow().is_empty());
        // No browser: remote, and the no-browser advice when that fails too.
        let run = Run::new(Err(needs())).remote_ok(Service::Defuddle);
        assert_eq!(text(&run.go(&DEFAULT).unwrap()), "from defuddle");
        let run = Run::new(Err(needs())).ready(|_| Readiness::SkipAll(None));
        assert_eq!(
            run.go(&DEFAULT).err().unwrap().to_string(),
            NO_BROWSER_FOR_JAVASCRIPT
        );
        // The browser fails: remote services after it.
        let run = Run::new(Err(needs()))
            .browser(Err(Error::Fetch("Browser navigation timed out".into())))
            .remote_ok(Service::Jina);
        assert_eq!(text(&run.go(&DEFAULT).unwrap()), "from jina");
    }

    #[test]
    fn a_shell_is_replaced_by_a_remote_reading_or_kept_with_every_reason() {
        let run = Run::new(Ok(shell())).remote_ok(Service::Defuddle);
        assert_eq!(text(&run.go(&DEFAULT).unwrap()), "from defuddle");
        let run =
            Run::new(Ok(shell())).browser(Err(Error::Fetch("Browser navigation timed out".into())));
        let kept = run.go(&DEFAULT).unwrap();
        assert_eq!(text(&kept), "# Shell");
        let FetchContent::Document(document) = &kept.content else {
            panic!()
        };
        assert_eq!(document.warnings.len(), 3);
        assert_eq!(document.warnings[0], JS_SHELL);
        assert!(
            document.warnings[1]
                .starts_with("Browser rendering failed (Browser navigation timed out)")
        );
        assert!(
            document.warnings[2]
                .starts_with("Remote extraction failed (HTTP 503 from the defuddle service;")
        );
        // Without consent the warnings are what they always were.
        let run = Run::new(Ok(shell())).ready(|_| Readiness::SkipAll(None));
        let kept = run.go(&DEFAULT).unwrap();
        let FetchContent::Document(document) = &kept.content else {
            panic!()
        };
        assert_eq!(document.warnings, [JS_SHELL]);
    }

    #[test]
    fn a_browser_first_order_falls_back_to_static_then_remote() {
        let order = [Step::Browser, Step::Static, Step::Remote(Service::Defuddle)];
        let run = Run::new(Ok(page("static text"))).browser(Err(Error::Fetch(
            "HTTP 403 for https://x.com/a: refused".into(),
        )));
        assert_eq!(text(&run.go(&order).unwrap()), "static text");
        // Both local steps fail: the browser's failure leads.
        let run = Run::new(Err(refused()))
            .browser(Err(Error::Fetch("Browser navigation timed out".into())))
            .remote_ok(Service::Defuddle);
        assert_eq!(text(&run.go(&order).unwrap()), "from defuddle");
        let run = Run::new(Err(refused()))
            .browser(Err(Error::Fetch("Browser navigation timed out".into())))
            .ready(|_| Readiness::SkipAll(None));
        assert_eq!(
            run.go(&order).err().unwrap().to_string(),
            "Browser navigation timed out"
        );
        // A configured order may put a remote service first.
        let run = Run::new(Ok(page("static text"))).remote_ok(Service::Jina);
        assert_eq!(
            text(
                &run.go(&[Step::Remote(Service::Jina), Step::Static])
                    .unwrap()
            ),
            "from jina"
        );
        // An order whose only step cannot run says so.
        let run = Run::new(Ok(page("unused")));
        let message = run.go(&[Step::Browser]).err().unwrap().to_string();
        assert!(message.starts_with("No local browser"), "{message}");
    }

    #[test]
    fn a_service_turned_away_is_a_failure_and_what_works_is_said_once() {
        // The next service reads the page.
        let run = Run::new(Err(refused()))
            .turned_away(Service::Defuddle)
            .remote_ok(Service::Jina);
        assert_eq!(text(&run.go(&DEFAULT).unwrap()), "from jina");
        // Every service fails: the local failure leads, each service says
        // why, and what works follows once.
        let run = Run::new(Err(refused())).turned_away(Service::Jina);
        let message = run.go(&DEFAULT).err().unwrap().to_string();
        assert!(
            message.starts_with(&format!(
                "{}; remote services failed as well (HTTP 503 from the defuddle service; The jina service was shown a challenge page instead of the content; HTTP 503 from the cloudflare service); Zhihu refuses automated clients; open the page in your browser",
                refused()
            )),
            "{message}"
        );
        assert_eq!(
            message.matches("Webpage, HTML Only").count(),
            1,
            "{message}"
        );
        // A local failure that already says what works is not repeated.
        let site = super::super::http_failure(
            reqwest::StatusCode::FORBIDDEN,
            None,
            &zhihu(),
            &Default::default(),
        );
        let shown = site.to_string();
        let run = Run::new(Err(site)).turned_away(Service::Jina);
        let message = run.go(&DEFAULT).err().unwrap().to_string();
        assert!(message.starts_with(&shown), "{message}");
        assert_eq!(
            message.matches("Webpage, HTML Only").count(),
            1,
            "{message}"
        );
        // Remote services only: the site's refusal leads.
        let run = Run::new(Ok(page("unused"))).turned_away(Service::Jina);
        let message = run
            .go(&[Step::Remote(Service::Defuddle), Step::Remote(Service::Jina)])
            .err()
            .unwrap()
            .to_string();
        assert!(
            message.starts_with("Zhihu refuses automated clients; open the page in your browser"),
            "{message}"
        );
        assert!(
            message.ends_with("; the remote services tried failed (HTTP 503 from the defuddle service; The jina service was shown a challenge page instead of the content)"),
            "{message}"
        );
        // Ordinary service failures keep their wording.
        let run = Run::new(Ok(page("unused")));
        let message = run
            .go(&[Step::Remote(Service::Defuddle)])
            .err()
            .unwrap()
            .to_string();
        assert_eq!(
            message,
            "No strategy could read the page: HTTP 503 from the defuddle service"
        );
    }

    #[test]
    fn a_static_login_refusal_skips_the_unauthenticated_browser_and_tries_remote() {
        let x_status = url::Url::parse("https://x.com/foxshuo/status/2130328664705536184").unwrap();
        let login = sites::Shown::html(
            &x_status,
            r#"<html><body><main><div>This post is only available in the X app</div></main></body></html>"#,
        )
        .refusal()
        .and_then(sites::Refusal::message)
        .expect("X login refusal");
        assert!(login.contains(sites::LOGIN_PAGE), "{login}");

        // With remote allowed: skips browser, defuddle succeeds with read_past_notice.
        let run = Run::new(Err(Error::Fetch(login.clone())))
            .browser(Err(Error::Fetch(
                "Browser wait_for_selector timed out".into(),
            )))
            .remote_ok(Service::Defuddle);
        let outcome = run.go(&DEFAULT).unwrap();
        assert_eq!(text(&outcome), "from defuddle");
        assert!(
            !run.rendered.get(),
            "unauthenticated browser must be skipped on login refusal"
        );
        assert_eq!(*run.asked.borrow(), [Service::Defuddle]);
        let FetchContent::Document(document) = &outcome.content else {
            panic!()
        };
        assert!(
            document
                .warnings
                .iter()
                .any(|w| w.contains("X showed a login page instead of the page")),
            "{:?}",
            document.warnings
        );

        // Without remote consent: skips browser and preserves the X login refusal.
        let run = Run::new(Err(Error::Fetch(login.clone())))
            .browser(Err(Error::Fetch(
                "Browser wait_for_selector timed out".into(),
            )))
            .ready(|_| Readiness::SkipAll(None));
        assert_eq!(run.go(&DEFAULT).err().unwrap().to_string(), login);
        assert!(!run.rendered.get());
    }

    #[test]
    fn browser_404_and_410_block_remote_fallback() {
        for status in ["HTTP 404 Not Found", "HTTP 410 Gone"] {
            let run = Run::new(Err(Error::Fetch(JS_REQUIRED.into())))
                .browser(Err(Error::Fetch(status.into())))
                .remote_ok(Service::Defuddle);
            let error = run.go(&DEFAULT).err().unwrap().to_string();
            assert_eq!(error, status);
            assert!(run.rendered.get());
            assert!(
                run.asked.borrow().is_empty(),
                "remote fallback must be blocked after browser {status}"
            );
        }
    }

    #[test]
    fn soft_404_and_invalid_text_block_remote_fallback() {
        for message in [
            "The server returned an HTTP success response containing a 404 error page. Check the URL or request a new link.",
            "The server returned an HTTP success response containing a 410 error page. Check the URL or request a new link.",
            "Invalid text response. Expected text but found binary data.",
        ] {
            let run = Run::new(Err(Error::Fetch(message.into()))).remote_ok(Service::Defuddle);
            let error = run.go(&DEFAULT).err().unwrap().to_string();
            assert_eq!(error, message);
            assert!(
                run.asked.borrow().is_empty(),
                "remote fallback must be blocked for: {message}"
            );
            assert!(!remote_may_help(&Error::Fetch(message.into())));
        }
    }

    #[test]
    fn script_gated_verification_page_without_browser_suggests_doctor_fix() {
        let bilibili =
            url::Url::parse("https://www.bilibili.com/opus/1278577056406306839").unwrap();
        let refusal = sites::Shown::html(
            &bilibili,
            r#"<title>验证码_哔哩哔哩</title><body><div id="risk-captcha-app"></div></body>"#,
        )
        .refusal()
        .and_then(sites::Refusal::message)
        .expect("Bilibili verification refusal");
        let run = Run::new(Err(Error::Fetch(refusal.clone()))).ready(|_| Readiness::SkipAll(None));
        let error = run.go(&DEFAULT).err().unwrap().to_string();
        assert!(error.starts_with(&refusal), "{error}");
        assert!(
            error.contains(NO_BROWSER_FOR_REFUSAL),
            "missing browser hint should suggest 'markitai doctor --fix': {error}"
        );
    }

    #[test]
    fn trace_records_direct_hit_fallbacks_js_shell_keep_and_failures() {
        use crate::{FetchAttempt, fetch_chain_from_attempts};

        let traced = |run: &Run, steps: &[Step]| -> (Result<FetchOutcome>, Vec<FetchAttempt>) {
            let trace = super::super::Trace::default();
            let ready = run.ready;
            let result = run_traced(
                steps,
                Attempts {
                    static_fetch: &mut || {
                        run.static_answer
                            .borrow_mut()
                            .take()
                            .expect("one static request")
                    },
                    browser_ready: &|| run.browser.is_some(),
                    browser_strategy: "playwright",
                    render: &mut |_| {
                        run.rendered.set(true);
                        run.browser
                            .as_ref()
                            .expect("a browser")
                            .borrow_mut()
                            .take()
                            .expect("one render")
                    },
                    remote_ready: &mut |service| ready(service),
                    remote: &mut |service| {
                        run.asked.borrow_mut().push(service);
                        if run.remote_ok == Some(service) {
                            Ok(page(&format!("from {}", service.name())))
                        } else if run.turned_away == Some(service) {
                            Err(Error::Fetch(
                                sites::Refusal::Challenge.read_by(service.name()),
                            ))
                        } else {
                            Err(Error::Fetch(format!(
                                "HTTP 503 from the {} service",
                                service.name()
                            )))
                        }
                    },
                    what_works: sites::what_works(&zhihu()),
                },
                &trace,
            );
            (result, trace.into_attempts())
        };

        // Direct static hit records [static(ok)] with no reason.
        let run = Run::new(Ok(page("direct")));
        let (res, attempts) = traced(&run, &DEFAULT);
        assert!(res.is_ok());
        assert_eq!(attempts, [FetchAttempt::ok("static")]);
        assert_eq!(fetch_chain_from_attempts(&attempts), ["static"]);

        // Static JS-required -> playwright success records static failure reason before playwright ok.
        let run = Run::new(Err(Error::Fetch(JS_REQUIRED.into())))
            .browser(Ok(page("rendered")))
            .ready(|_| Readiness::SkipAll(None));
        let (res, attempts) = traced(&run, &DEFAULT);
        assert!(res.is_ok());
        assert_eq!(
            attempts,
            [
                FetchAttempt::failed("static", Some(JS_REQUIRED.into())),
                FetchAttempt::ok("playwright"),
            ]
        );
        assert_eq!(
            fetch_chain_from_attempts(&attempts),
            ["static", "playwright"]
        );

        // JS shell -> playwright success records empty-shell reason on static before playwright ok.
        let run = Run::new(Ok(shell()))
            .browser(Ok(page("rendered shell")))
            .ready(|_| Readiness::SkipAll(None));
        let (res, attempts) = traced(&run, &DEFAULT);
        assert_eq!(text(&res.unwrap()), "rendered shell");
        assert_eq!(
            attempts,
            [
                FetchAttempt::failed("static", Some(JS_SHELL_ATTEMPT_REASON.into())),
                FetchAttempt::ok("playwright"),
            ]
        );

        // JS shell kept after playwright fails records static(failed) -> playwright(failed) -> static(ok, partial_text).
        let run = Run::new(Ok(shell()))
            .browser(Err(Error::Fetch("Browser navigation timed out".into())))
            .ready(|_| Readiness::SkipAll(None));
        let (res, attempts) = traced(&run, &DEFAULT);
        assert_eq!(text(&res.unwrap()), "# Shell");
        assert_eq!(
            attempts,
            [
                FetchAttempt::failed("static", Some(JS_SHELL_ATTEMPT_REASON.into())),
                FetchAttempt::failed("playwright", Some("Browser navigation timed out".into())),
                FetchAttempt::ok_with_code("static", "partial_text"),
            ]
        );
        assert_eq!(
            fetch_chain_from_attempts(&attempts),
            ["static", "playwright", "static"]
        );

        // 1. JS shell kept when browser is missing and remotes skipped records browser_unavailable and static(ok, partial_text).
        let run = Run::new(Ok(shell())).ready(|_| Readiness::SkipAll(None));
        let (res, attempts) = traced(&run, &DEFAULT);
        assert_eq!(text(&res.unwrap()), "# Shell");
        assert_eq!(
            attempts,
            [
                FetchAttempt::failed("static", Some(JS_SHELL_ATTEMPT_REASON.into())),
                FetchAttempt::failed_with_code(
                    "playwright",
                    "browser_unavailable",
                    Some(NO_BROWSER_ATTEMPT_REASON.into()),
                ),
                FetchAttempt::ok_with_code("static", "partial_text"),
            ]
        );
        assert_eq!(
            fetch_chain_from_attempts(&attempts),
            ["static", "playwright", "static"]
        );

        // 2. JS_REQUIRED + no browser + remotes skipped records browser_unavailable and preserves NO_BROWSER_FOR_JAVASCRIPT error.
        let run =
            Run::new(Err(Error::Fetch(JS_REQUIRED.into()))).ready(|_| Readiness::SkipAll(None));
        let (res, attempts) = traced(&run, &DEFAULT);
        assert_eq!(res.err().unwrap().to_string(), NO_BROWSER_FOR_JAVASCRIPT);
        assert_eq!(
            attempts,
            [
                FetchAttempt::failed("static", Some(JS_REQUIRED.into())),
                FetchAttempt::failed_with_code(
                    "playwright",
                    "browser_unavailable",
                    Some(NO_BROWSER_ATTEMPT_REASON.into()),
                ),
            ]
        );
        assert_eq!(
            fetch_chain_from_attempts(&attempts),
            ["static", "playwright"]
        );

        // 3. JS shell kept under static-only order promotes single static to ok(partial_text).
        let run = Run::new(Ok(shell())).ready(|_| Readiness::SkipAll(None));
        let (res, attempts) = traced(&run, &[Step::Static]);
        assert_eq!(text(&res.unwrap()), "# Shell");
        assert_eq!(
            attempts,
            [FetchAttempt::ok_with_code("static", "partial_text")]
        );
        assert_eq!(fetch_chain_from_attempts(&attempts), ["static"]);

        // 4. Static HTTP 403 refusal sets local_over so Step::Browser is never recorded as browser_unavailable.
        let run = Run::new(Err(refused())).ready(|_| Readiness::SkipAll(None));
        let (res, attempts) = traced(&run, &DEFAULT);
        assert_eq!(res.err().unwrap().to_string(), refused().to_string());
        assert_eq!(
            attempts,
            [FetchAttempt::failed(
                "static",
                Some("HTTP 403: the site refused access".into())
            )]
        );
        assert_eq!(fetch_chain_from_attempts(&attempts), ["static"]);

        // Missing browser uses attempts.browser_strategy (covering "attach" as well as "playwright").
        let trace = super::super::Trace::default();
        let mut static_once = Some(Err(Error::Fetch(JS_REQUIRED.into())));
        let attach_res = run_traced(
            &DEFAULT,
            Attempts {
                static_fetch: &mut || static_once.take().expect("one static request"),
                browser_ready: &|| false,
                browser_strategy: "attach",
                render: &mut |_| unreachable!("browser not ready"),
                remote_ready: &mut |_| Readiness::SkipAll(None),
                remote: &mut |_| unreachable!("remotes skipped"),
                what_works: String::new(),
            },
            &trace,
        );
        assert_eq!(
            attach_res.err().unwrap().to_string(),
            NO_BROWSER_FOR_JAVASCRIPT
        );
        assert_eq!(
            trace.into_attempts(),
            [
                FetchAttempt::failed("static", Some(JS_REQUIRED.into())),
                FetchAttempt::failed_with_code(
                    "attach",
                    "browser_unavailable",
                    Some(NO_BROWSER_ATTEMPT_REASON.into()),
                ),
            ]
        );

        // JS shell kept after playwright and remotes fail records every failure reason and ends static(ok, partial_text).
        let run = Run::new(Ok(shell()))
            .browser(Err(Error::Fetch("Browser navigation timed out".into())))
            .ready(|service| match service {
                Service::Defuddle => Readiness::Ready,
                _ => Readiness::SkipService,
            });
        let (res, attempts) = traced(&run, &DEFAULT);
        assert_eq!(text(&res.unwrap()), "# Shell");
        assert_eq!(
            attempts,
            [
                FetchAttempt::failed("static", Some(JS_SHELL_ATTEMPT_REASON.into())),
                FetchAttempt::failed("playwright", Some("Browser navigation timed out".into())),
                FetchAttempt::failed(
                    "defuddle",
                    Some("HTTP 503 from the defuddle service".into())
                ),
                FetchAttempt::ok_with_code("static", "partial_text"),
            ]
        );
        assert_eq!(
            fetch_chain_from_attempts(&attempts),
            ["static", "playwright", "defuddle", "static"]
        );

        // Static HTTP 403 refusal skips browser and falls through defuddle -> jina with reasons.
        let run = Run::new(Err(refused())).remote_ok(Service::Jina);
        let (res, attempts) = traced(&run, &DEFAULT);
        assert_eq!(text(&res.unwrap()), "from jina");
        assert_eq!(
            attempts,
            [
                FetchAttempt::failed("static", Some("HTTP 403: the site refused access".into())),
                FetchAttempt::failed(
                    "defuddle",
                    Some("HTTP 503 from the defuddle service".into())
                ),
                FetchAttempt::ok("jina"),
            ]
        );
        assert_eq!(
            fetch_chain_from_attempts(&attempts),
            ["static", "defuddle", "jina"]
        );

        // Failure chain propagates all attempted steps with concise failure reasons without skipped ones.
        let run = Run::new(Err(Error::Fetch(JS_REQUIRED.into())))
            .browser(Err(Error::Fetch("Browser navigation timed out".into())))
            .ready(|service| match service {
                Service::Cloudflare => Readiness::SkipService,
                _ => Readiness::Ready,
            });
        let (res, attempts) = traced(&run, &DEFAULT);
        assert!(res.is_err());
        assert_eq!(
            attempts,
            [
                FetchAttempt::failed("static", Some(JS_REQUIRED.into())),
                FetchAttempt::failed("playwright", Some("Browser navigation timed out".into())),
                FetchAttempt::failed(
                    "defuddle",
                    Some("HTTP 503 from the defuddle service".into())
                ),
                FetchAttempt::failed("jina", Some("HTTP 503 from the jina service".into())),
            ]
        );
        assert_eq!(
            fetch_chain_from_attempts(&attempts),
            ["static", "playwright", "defuddle", "jina"]
        );

        // Browser-first order falling back to static records playwright 403 reason before static ok.
        let order = [Step::Browser, Step::Static, Step::Remote(Service::Defuddle)];
        let run = Run::new(Ok(page("static text"))).browser(Err(Error::Fetch(
            "HTTP 403 for https://x.com/a?token=secret: refused".into(),
        )));
        let (res, attempts) = traced(&run, &order);
        assert_eq!(text(&res.unwrap()), "static text");
        assert_eq!(
            attempts,
            [
                FetchAttempt::failed("playwright", Some("HTTP 403: refused".into())),
                FetchAttempt::ok("static"),
            ]
        );
        assert_eq!(
            fetch_chain_from_attempts(&attempts),
            ["playwright", "static"]
        );

        // Static HTTP 403 (with query token stripped) followed by configured browser fallback
        // when a site refusal/challenge triggers browser rendering.
        let run = Run::new(Err(Error::Fetch(
            "HTTP 403 for https://example.com/a?api_key=secret: the site's Cloudflare bot check refused this client; open the page in your browser and save it (File > Save Page As…, 'Webpage, HTML Only'), then convert the saved file".into(),
        )))
        .remote_ok(Service::Defuddle);
        let (res, attempts) = traced(&run, &DEFAULT);
        assert_eq!(text(&res.unwrap()), "from defuddle");
        assert_eq!(
            attempts,
            [
                FetchAttempt::failed(
                    "static",
                    Some("HTTP 403: the site's Cloudflare bot check refused this client".into()),
                ),
                FetchAttempt::ok("defuddle"),
            ]
        );
    }
}
