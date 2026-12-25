//! The GitHub workflows, read as GitHub reads them before it runs anything:
//! every file is YAML, every job is one GitHub accepts, and the jobs, steps,
//! inputs and matrix entries its expressions name are there. GitHub says so
//! only once a workflow is pushed, and some of it only when the job runs.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use yaml_serde::Value;

const CALLED: &str = "./.github/workflows/";

/// What is wrong with these workflow files (name, text), one line each.
fn problems(files: &BTreeMap<String, String>) -> Vec<String> {
    let mut wrong = Vec::new();
    let mut parsed = BTreeMap::new();
    for (name, text) in files {
        match yaml_serde::from_str::<Value>(text) {
            Ok(workflow) => drop(parsed.insert(name.as_str(), workflow)),
            Err(error) => wrong.push(format!("{name}: not YAML: {error}")),
        }
    }
    for (name, workflow) in &parsed {
        let mut say = |problem: String| wrong.push(format!("{name}: {problem}"));
        let Some(jobs) = workflow.get("jobs").and_then(Value::as_mapping) else {
            say("no jobs".into());
            continue;
        };
        if workflow.get("on").is_none() {
            say("no `on`".into());
        }
        let inputs = declared_inputs(workflow);
        let jobs: BTreeMap<&str, &Value> = jobs
            .iter()
            .filter_map(|(key, job)| Some((key.as_str()?, job)))
            .collect();
        // Outside the jobs only the inputs can be checked (`env`, `concurrency`, `run-name`).
        for (key, value) in workflow.as_mapping().into_iter().flatten() {
            if key.as_str() == Some("jobs") {
                continue;
            }
            for (path, text) in strings(value) {
                match expressions(text, false) {
                    Ok(found) => {
                        for expression in found {
                            for reference in references(&expression, "inputs") {
                                if !inputs.contains(&reference[0]) {
                                    say(format!("{path}: no input `{}`", reference[0]));
                                }
                            }
                        }
                    }
                    Err(problem) => say(format!("{path}: {problem}")),
                }
            }
        }
        for (job_name, job) in &jobs {
            let mut say = |problem: String| say(format!("job {job_name}: {problem}"));
            let needs = names(job.get("needs"));
            for needed in &needs {
                if !jobs.contains_key(needed.as_str()) || needed == job_name {
                    say(format!("needs `{needed}`, which is no other job here"));
                }
            }
            let mut ids = BTreeSet::new();
            match job.get("uses").and_then(Value::as_str) {
                Some(target) => {
                    if job.get("steps").is_some() || job.get("runs-on").is_some() {
                        say("calls a workflow and has steps or a runner of its own".into());
                    }
                    if let Some(file) = target.strip_prefix(CALLED) {
                        match parsed.get(file).map(call_inputs) {
                            // One that is not YAML has been named already.
                            None if files.contains_key(file) => {}
                            None => say(format!("calls {file}, which is not here")),
                            Some(None) => {
                                say(format!("calls {file}, which takes no workflow_call"))
                            }
                            Some(Some(declared)) => {
                                let given = job
                                    .get("with")
                                    .and_then(Value::as_mapping)
                                    .map(|with| with.keys().filter_map(Value::as_str).collect())
                                    .unwrap_or_else(BTreeSet::new);
                                for key in &given {
                                    if !declared.contains_key(key) {
                                        say(format!(
                                            "gives {file} `{key}`, which it does not take"
                                        ));
                                    }
                                }
                                for (key, required) in &declared {
                                    if *required && !given.contains(key) {
                                        say(format!("leaves out `{key}`, which {file} requires"));
                                    }
                                }
                                if let Some(callee) = parsed.get(file)
                                    && let Some(caller_perms) = effective_permissions(job, workflow)
                                {
                                    for (callee_job_name, callee_job) in callee
                                        .get("jobs")
                                        .and_then(Value::as_mapping)
                                        .into_iter()
                                        .flatten()
                                    {
                                        let Some(callee_job_name) = callee_job_name.as_str() else {
                                            continue;
                                        };
                                        if let Some(requested) =
                                            effective_permissions(callee_job, callee)
                                        {
                                            for (scope, level) in requested {
                                                let granted =
                                                    caller_perms.get(&scope).copied().unwrap_or(0);
                                                if level > granted {
                                                    say(format!(
                                                        "calls {file} whose job `{callee_job_name}` requests `{scope}` permission beyond caller grant"
                                                    ));
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                None => {
                    if job.get("runs-on").is_none() {
                        say("no runner".into());
                    }
                    let steps = job.get("steps").and_then(Value::as_sequence);
                    if steps.is_none_or(|steps| steps.is_empty()) {
                        say("no steps".into());
                    }
                    for (index, step) in steps.into_iter().flatten().enumerate() {
                        if step.get("run").is_some() == step.get("uses").is_some() {
                            say(format!(
                                "step {}: one of `run` and `uses`, not both or neither",
                                index + 1
                            ));
                        }
                        if let Some(id) = step.get("id").and_then(Value::as_str)
                            && !ids.insert(id.to_owned())
                        {
                            say(format!("two steps are `{id}`"));
                        }
                    }
                }
            }
            let matrix = matrix_keys(job);
            for (path, text) in strings(job) {
                let found = match expressions(text, path.ends_with("if")) {
                    Ok(found) => found,
                    Err(problem) => {
                        say(format!("{path}: {problem}"));
                        continue;
                    }
                };
                for expression in found {
                    for reference in references(&expression, "steps") {
                        if !ids.contains(&reference[0]) {
                            say(format!("{path}: no step `{}`", reference[0]));
                        }
                    }
                    for reference in references(&expression, "inputs") {
                        if !inputs.contains(&reference[0]) {
                            say(format!("{path}: no input `{}`", reference[0]));
                        }
                    }
                    for reference in references(&expression, "matrix") {
                        if matrix
                            .as_ref()
                            .is_some_and(|keys| !keys.contains(&reference[0]))
                        {
                            say(format!("{path}: no matrix entry `{}`", reference[0]));
                        }
                    }
                    for reference in references(&expression, "needs") {
                        let needed = &reference[0];
                        if !needs.contains(needed) {
                            say(format!(
                                "{path}: reads `{needed}`, which the job does not need"
                            ));
                            continue;
                        }
                        let (Some("outputs"), Some(output), Some(other)) = (
                            reference.get(1).map(String::as_str),
                            reference.get(2),
                            jobs.get(needed.as_str()),
                        ) else {
                            continue;
                        };
                        let declared = match other.get("uses").and_then(Value::as_str) {
                            // A called workflow's outputs are its `workflow_call` ones.
                            Some(target) => target
                                .strip_prefix(CALLED)
                                .and_then(|file| parsed.get(file))
                                .and_then(|callee| {
                                    callee.get("on")?.get("workflow_call")?.get("outputs")
                                }),
                            None => other.get("outputs"),
                        };
                        if declared.is_none_or(|outputs| outputs.get(output.as_str()).is_none()) {
                            say(format!("{path}: `{needed}` has no output `{output}`"));
                        }
                    }
                }
            }
        }
    }
    wrong
}

/// One name or a list of them.
fn names(value: Option<&Value>) -> BTreeSet<String> {
    match value {
        Some(Value::String(name)) => BTreeSet::from([name.clone()]),
        Some(Value::Sequence(list)) => list
            .iter()
            .filter_map(|name| name.as_str().map(str::to_owned))
            .collect(),
        _ => BTreeSet::new(),
    }
}

/// The inputs a run can have, from a person or from a calling workflow.
fn declared_inputs(workflow: &Value) -> BTreeSet<String> {
    ["workflow_dispatch", "workflow_call"]
        .iter()
        .filter_map(|event| workflow.get("on")?.get(event)?.get("inputs")?.as_mapping())
        .flat_map(|inputs| inputs.keys().filter_map(Value::as_str).map(str::to_owned))
        .collect()
}

/// A callable workflow's inputs and whether each is required; None when it cannot be called.
fn call_inputs(workflow: &Value) -> Option<BTreeMap<&str, bool>> {
    let call = workflow.get("on")?.as_mapping()?.get("workflow_call")?;
    Some(
        call.get("inputs")
            .and_then(Value::as_mapping)
            .into_iter()
            .flatten()
            .filter_map(|(key, input)| {
                Some((
                    key.as_str()?,
                    input.get("required").and_then(Value::as_bool) == Some(true),
                ))
            })
            .collect(),
    )
}

/// The entries a job's matrix has; None when an expression decides them.
fn matrix_keys(job: &Value) -> Option<BTreeSet<String>> {
    let matrix = job.get("strategy")?.get("matrix")?.as_mapping()?;
    let mut keys = BTreeSet::new();
    for (key, value) in matrix {
        match (key.as_str()?, value) {
            ("include", Value::Sequence(entries)) => {
                for entry in entries {
                    keys.extend(
                        entry
                            .as_mapping()?
                            .keys()
                            .filter_map(Value::as_str)
                            .map(str::to_owned),
                    );
                }
            }
            ("include", _) => return None,
            ("exclude", _) => {}
            (key, _) => drop(keys.insert(key.to_owned())),
        }
    }
    Some(keys)
}

/// Every string under `value`, with the keys that lead to it.
fn strings(value: &Value) -> Vec<(String, &str)> {
    fn walk<'a>(value: &'a Value, path: &str, found: &mut Vec<(String, &'a str)>) {
        match value {
            Value::String(text) => found.push((path.to_owned(), text)),
            Value::Sequence(list) => {
                for (index, item) in list.iter().enumerate() {
                    let name = item
                        .get("name")
                        .or_else(|| item.get("id"))
                        .and_then(Value::as_str);
                    let item_path = match name {
                        Some(name) => format!("{path}[{name}]"),
                        None => format!("{path}[{}]", index + 1),
                    };
                    walk(item, &item_path, found);
                }
            }
            Value::Mapping(entries) => {
                for (key, item) in entries {
                    let key = key.as_str().unwrap_or("?");
                    let separator = if path.is_empty() { "" } else { "." };
                    walk(item, &format!("{path}{separator}{key}"), found);
                }
            }
            _ => {}
        }
    }
    let mut found = Vec::new();
    walk(value, "", &mut found);
    found
}

/// The expressions in `text`: what stands between `${{` and `}}`, or all of a
/// condition written without them.
fn expressions(text: &str, condition: bool) -> Result<Vec<String>, String> {
    let mut found = Vec::new();
    let mut rest = text;
    while let Some(start) = rest.find("${{") {
        let body = &rest[start + 3..];
        let mut quoted = false;
        let end = body.char_indices().find_map(|(index, character)| {
            if character == '\'' {
                quoted = !quoted;
            }
            (!quoted && body[index..].starts_with("}}")).then_some(index)
        });
        let Some(end) = end else {
            let shown: String = rest[start..].chars().take(40).collect();
            return Err(format!("an expression never closes: {shown}"));
        };
        found.push(body[..end].to_owned());
        rest = &body[end + 2..];
    }
    if condition && found.is_empty() {
        found.push(text.to_owned());
    }
    Ok(found)
}

/// What an expression reads from `context`: `steps.key.outputs.hit` is
/// `["key", "outputs", "hit"]` of `steps`. Words inside its strings are not read.
fn references(expression: &str, context: &str) -> Vec<Vec<String>> {
    let mut quoted = false;
    let plain: String = expression
        .chars()
        .map(|character| {
            if character == '\'' {
                quoted = !quoted;
                ' '
            } else if quoted {
                ' '
            } else {
                character
            }
        })
        .collect();
    plain
        .split(|character: char| !(character.is_ascii_alphanumeric() || "_-.".contains(character)))
        .filter_map(|word| word.strip_prefix(context)?.strip_prefix('.'))
        .map(|rest| rest.split('.').map(str::to_owned).collect::<Vec<_>>())
        .filter(|parts| !parts[0].is_empty())
        .collect()
}

/// Effective `permissions` mapping for a job (job-level overrides workflow-level).
/// Returns `None` when neither declares `permissions` (GitHub default).
fn effective_permissions(job: &Value, workflow: &Value) -> Option<BTreeMap<String, u8>> {
    let raw = job
        .get("permissions")
        .or_else(|| workflow.get("permissions"))?;
    let map = raw.as_mapping()?;
    Some(
        map.iter()
            .filter_map(|(k, v)| {
                let level = match v.as_str()? {
                    "none" => 0,
                    "read" => 1,
                    "write" => 2,
                    _ => return None,
                };
                Some((k.as_str()?.to_owned(), level))
            })
            .collect(),
    )
}

#[test]
fn the_workflows_are_ones_github_accepts() {
    let directory = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../.github/workflows");
    let mut files = BTreeMap::new();
    for entry in std::fs::read_dir(&directory).unwrap() {
        let path = entry.unwrap().path();
        if path
            .extension()
            .is_some_and(|extension| extension == "yml" || extension == "yaml")
        {
            let name = path.file_name().unwrap().to_str().unwrap().to_owned();
            files.insert(name, std::fs::read_to_string(&path).unwrap());
        }
    }
    assert!(files.len() >= 5, "{:?}", files.keys());
    let wrong = problems(&files);
    assert!(wrong.is_empty(), "\n{}", wrong.join("\n"));
}

/// A caller and the workflow it calls, with nothing wrong.
const CALLER: &str = r#"
on:
  workflow_dispatch:
    inputs:
      dry_run: { type: boolean, default: true }
jobs:
  plan:
    runs-on: ubuntu-24.04
    outputs:
      systems: ${{ steps.plan.outputs.systems }}
    steps:
      - id: plan
        run: echo 'systems=["linux"]' >> "$GITHUB_OUTPUT"
  build:
    needs: plan
    if: inputs.dry_run && needs.plan.outputs.systems != '[]'
    strategy:
      matrix:
        system: ${{ fromJSON(needs.plan.outputs.systems) }}
        include:
          - system: linux
            runner: ubuntu-24.04
    runs-on: ${{ matrix.runner }}
    steps:
      - id: built
        run: echo "${{ matrix.system }} ${{ format('{0}}}', github.ref) }}"
      - if: steps.built.outcome == 'success'
        uses: actions/upload-artifact@0000000000000000000000000000000000000000
  desktop:
    needs: [plan, build]
    uses: ./.github/workflows/called.yml
    with:
      platforms: ${{ needs.plan.outputs.systems }}
"#;
const CALLEE: &str = r#"
on:
  workflow_call:
    inputs:
      platforms: { type: string, required: true }
      archive: { type: string, default: build }
jobs:
  app:
    runs-on: ubuntu-24.04
    steps:
      - if: inputs.archive != 'artifact'
        run: echo "${{ inputs.platforms }}"
"#;

/// The problems of the pair above after `old` in one of them becomes `new`.
fn after(file: &str, old: &str, new: &str) -> Vec<String> {
    let mut files = BTreeMap::from([
        ("caller.yml".to_owned(), CALLER.to_owned()),
        ("called.yml".to_owned(), CALLEE.to_owned()),
    ]);
    let text = files.get_mut(file).unwrap();
    assert!(text.contains(old), "{old}");
    *text = text.replacen(old, new, 1);
    problems(&files)
}

#[test]
fn each_mistake_github_would_refuse_is_named() {
    assert_eq!(after("caller.yml", "plan", "plan"), Vec::<String>::new());
    let cases = [
        // A plain scalar cannot hold ": ", so the whole file is refused.
        (
            "caller.yml",
            "runs-on: ${{ matrix.runner }}",
            "runs-on: ${{ fromJSON('{\"a\": \"b\"}')[matrix.runner] }}",
            "caller.yml: not YAML",
        ),
        (
            "caller.yml",
            "needs: plan\n",
            "needs: prepare\n",
            "job build: needs `prepare`, which is no other job here",
        ),
        (
            "caller.yml",
            "needs: [plan, build]",
            "needs: [build]",
            "job desktop: with.platforms: reads `plan`, which the job does not need",
        ),
        (
            "caller.yml",
            "needs.plan.outputs.systems != '[]'",
            "needs.plan.outputs.runners != '[]'",
            "job build: if: `plan` has no output `runners`",
        ),
        (
            "caller.yml",
            "inputs.dry_run &&",
            "inputs.dryrun &&",
            "job build: if: no input `dryrun`",
        ),
        (
            "caller.yml",
            "${{ matrix.system }}",
            "${{ matrix.platform }}",
            "no matrix entry `platform`",
        ),
        (
            "caller.yml",
            "steps.built.outcome",
            "steps.build.outcome",
            "job build: steps[2].if: no step `build`",
        ),
        (
            "caller.yml",
            "      - id: built\n",
            "      - id: built\n        uses: actions/checkout@0000000000000000000000000000000000000000\n",
            "job build: step 1: one of `run` and `uses`, not both or neither",
        ),
        (
            "caller.yml",
            "github.ref) }}\"",
            "github.ref) }\"",
            "an expression never closes",
        ),
        (
            "caller.yml",
            "      platforms: ${{ needs.plan.outputs.systems }}",
            "      systems: ${{ needs.plan.outputs.systems }}",
            "job desktop: gives called.yml `systems`, which it does not take",
        ),
        (
            "caller.yml",
            "      platforms: ${{ needs.plan.outputs.systems }}",
            "      archive: artifact",
            "job desktop: leaves out `platforms`, which called.yml requires",
        ),
        (
            "caller.yml",
            "called.yml",
            "missing.yml",
            "job desktop: calls missing.yml, which is not here",
        ),
        (
            "called.yml",
            "  workflow_call:",
            "  workflow_dispatch:",
            "job desktop: calls called.yml, which takes no workflow_call",
        ),
        (
            "called.yml",
            "inputs.archive != 'artifact'",
            "inputs.archives != 'artifact'",
            "called.yml: job app: steps[1].if: no input `archives`",
        ),
    ];
    for (file, old, new, expected) in cases {
        let wrong = after(file, old, new);
        assert!(
            wrong.iter().any(|problem| problem.contains(expected)),
            "{expected}\n{}",
            wrong.join("\n")
        );
    }

    // A caller whose permissions do not cover a callee job's requested scope is refused.
    let perm_files = BTreeMap::from([
        (
            "caller.yml".to_owned(),
            r#"
on: workflow_dispatch
permissions: {}
jobs:
  call:
    permissions:
      contents: read
    uses: ./.github/workflows/called.yml
"#
            .to_owned(),
        ),
        (
            "called.yml".to_owned(),
            r#"
on:
  workflow_call:
permissions: {}
jobs:
  prune:
    runs-on: ubuntu-24.04
    permissions:
      contents: read
      actions: write
    steps:
      - run: echo ok
"#
            .to_owned(),
        ),
    ]);
    let perm_wrong = problems(&perm_files);
    assert!(
        perm_wrong
            .iter()
            .any(|p| p.contains("requests `actions` permission beyond caller grant")),
        "{perm_wrong:?}"
    );
}

fn load_workflows() -> BTreeMap<String, (String, Value)> {
    let directory = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../.github/workflows");
    let mut files = BTreeMap::new();
    for entry in std::fs::read_dir(&directory).unwrap() {
        let path = entry.unwrap().path();
        if path
            .extension()
            .is_some_and(|extension| extension == "yml" || extension == "yaml")
        {
            let name = path.file_name().unwrap().to_str().unwrap().to_owned();
            let text = std::fs::read_to_string(&path).unwrap();
            let value = yaml_serde::from_str::<Value>(&text).unwrap();
            files.insert(name, (text, value));
        }
    }
    files
}

#[test]
fn release_skip_tests_is_dry_run_only_and_ignored_when_publishing() {
    let workflows = load_workflows();
    let (_, release) = &workflows["release.yml"];

    // Declared only on workflow_dispatch, boolean, default false.
    let skip_tests = release["on"]["workflow_dispatch"]["inputs"]["skip_tests"]
        .as_mapping()
        .expect("release.yml must declare workflow_dispatch input skip_tests");
    assert_eq!(
        skip_tests.get("type").and_then(Value::as_str),
        Some("boolean")
    );
    assert_eq!(
        skip_tests.get("default").and_then(Value::as_bool),
        Some(false)
    );

    // prepare exports run_tests and guards skipping on non-publish workflow_dispatch.
    let prepare = &release["jobs"]["prepare"];
    assert!(
        prepare["outputs"]["run_tests"].as_str().is_some(),
        "prepare must export run_tests"
    );
    let mode_step = prepare["steps"]
        .as_sequence()
        .unwrap()
        .iter()
        .find(|step| step.get("id").and_then(Value::as_str) == Some("mode"))
        .expect("prepare must have mode step");
    let mode_run = mode_step["run"].as_str().unwrap();
    assert!(
        mode_run.contains(r#""$publish" != true"#)
            && mode_run.contains(r#""$EVENT" = workflow_dispatch"#)
            && mode_run.contains(r#""$SKIP_TESTS" = true"#),
        "prepare mode step must only skip tests on non-publishing workflow_dispatch:\n{mode_run}"
    );

    // test job unconditionally runs when publish == 'true' regardless of run_tests.
    let test_if = release["jobs"]["test"]["if"]
        .as_str()
        .expect("release.yml test job must have an if condition");
    assert!(
        test_if.contains("needs.prepare.outputs.publish == 'true'")
            && test_if.contains("||")
            && test_if.contains("needs.prepare.outputs.run_tests == 'true'"),
        "release.yml test job must always run when publish == 'true': {test_if}"
    );

    // github-release still depends on test.
    let gh_needs = names(release["jobs"]["github-release"].get("needs"));
    assert!(gh_needs.contains("test"));
}

#[test]
fn desktop_web_concurrency_isolates_release_artifact_runs() {
    let workflows = load_workflows();
    let (_, desktop) = &workflows["desktop-web.yml"];

    let group = desktop["concurrency"]["group"]
        .as_str()
        .expect("desktop-web.yml must declare concurrency.group");
    assert!(
        group.contains("github.workflow") && group.contains("inputs.archive"),
        "desktop-web.yml concurrency.group must isolate by github.workflow and inputs.archive: {group}"
    );
    let cancel = desktop["concurrency"]["cancel-in-progress"]
        .as_str()
        .expect("desktop-web.yml concurrency.cancel-in-progress must be an expression");
    assert!(
        cancel.contains("github.event_name == 'push'")
            && cancel.contains("github.ref != 'refs/heads/main'"),
        "desktop-web.yml must only cancel superseded non-main pushes: {cancel}"
    );

    // Record what was built (Windows) matches macOS/Linux (not gated on steps.e2e.outcome).
    let win_record = desktop["jobs"]["app"]["steps"]
        .as_sequence()
        .unwrap()
        .iter()
        .find(|step| {
            step.get("name").and_then(Value::as_str) == Some("Record what was built (Windows)")
        })
        .expect("desktop-web.yml must have Record what was built (Windows)");
    let win_if = win_record["if"].as_str().unwrap();
    assert!(
        !win_if.contains("steps.e2e"),
        "unexpected e2e gate: {win_if}"
    );
    assert!(win_if.contains("steps.app.outcome == 'success'"));
}

#[test]
fn check_decouples_intel_lint_balances_shards_and_scopes_cache_pruning() {
    let workflows = load_workflows();
    let (check_text, check) = &workflows["check.yml"];
    let jobs = check["jobs"].as_mapping().unwrap();

    // intel-build must not run clippy; intel-lint runs clippy as a sibling job needing intel-build.
    let intel_build_steps = check["jobs"]["intel-build"]["steps"].as_sequence().unwrap();
    assert!(
        intel_build_steps.iter().all(|step| {
            !step
                .get("run")
                .and_then(Value::as_str)
                .is_some_and(|run| run.contains("--lint"))
        }),
        "intel-build must not run --lint (it blocks intel-test)"
    );

    let intel_lint = jobs
        .get("intel-lint")
        .expect("check.yml must have sibling intel-lint job");
    assert!(names(intel_lint.get("needs")).contains("intel-build"));
    let intel_lint_runs_clippy = intel_lint["steps"]
        .as_sequence()
        .unwrap()
        .iter()
        .any(|step| {
            step.get("run")
                .and_then(Value::as_str)
                .is_some_and(|run| run.contains("--lint"))
        });
    assert!(
        intel_lint_runs_clippy,
        "intel-lint must run check.py --lint"
    );

    // intel-test starts right after intel-build (not waiting for intel-lint), uses hash sharding,
    // and does not install Rust.
    let intel_test = &check["jobs"]["intel-test"];
    let intel_test_needs = names(intel_test.get("needs"));
    assert!(intel_test_needs.contains("intel-build"));
    assert!(!intel_test_needs.contains("intel-lint"));
    let intel_test_steps = intel_test["steps"].as_sequence().unwrap();
    assert!(
        intel_test_steps.iter().all(|step| {
            !step
                .get("run")
                .and_then(Value::as_str)
                .is_some_and(|run| run.contains("rustup toolchain install"))
        }),
        "intel-test should not install Rust (check.py invokes cargo-nextest directly)"
    );
    let shard_run = intel_test_steps
        .iter()
        .filter_map(|step| step.get("run").and_then(Value::as_str))
        .find(|run| run.contains("--run-tests"))
        .expect("intel-test must invoke check.py --run-tests");
    assert!(
        shard_run.contains("hash:$SHARD/2"),
        "expected hash sharding: {shard_run}"
    );
    assert!(
        !shard_run.contains("count:$SHARD/2"),
        "unexpected count sharding: {shard_run}"
    );

    // Cache key uses Rust-only vendor-key, never HEAD:vendor.
    assert!(!check_text.contains("HEAD:vendor"));
    assert!(check_text.contains("ci_cache.py vendor-key"));

    // Only prune-caches requests actions: write.
    for (job_name, job) in jobs {
        let name = job_name.as_str().unwrap();
        let perms = effective_permissions(job, check).unwrap_or_default();
        if name == "prune-caches" {
            assert_eq!(perms.get("actions").copied(), Some(2));
        } else {
            assert_eq!(
                perms.get("actions").copied().unwrap_or(0),
                0,
                "job {name} must not request actions permission"
            );
        }
    }

    // plan narrows docs-only changes for both push and pull_request and exports docs_only.
    assert!(
        check["jobs"]["plan"]["outputs"]["docs_only"]
            .as_str()
            .is_some()
    );
    let plan_run = check["jobs"]["plan"]["steps"][0]["run"].as_str().unwrap();
    assert!(plan_run.contains("pull_request") && plan_run.contains("docs_only=true"));
}

#[test]
fn workflows_pin_runners_align_action_shas_and_enforce_hygiene_contracts() {
    let workflows = load_workflows();

    // No workflow may float on ubuntu-latest, and shared actions must pin one SHA across all workflows.
    let mut action_shas: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for (file, (text, value)) in &workflows {
        assert!(
            !text.contains("ubuntu-latest"),
            "{file} must pin ubuntu-24.04 instead of ubuntu-latest"
        );
        for (_, s) in strings(value) {
            if let Some((action, sha)) = s.split_once('@')
                && matches!(
                    action,
                    "actions/checkout"
                        | "actions/setup-python"
                        | "actions/upload-artifact"
                        | "actions/download-artifact"
                        | "actions/cache/restore"
                        | "actions/cache/save"
                )
            {
                action_shas
                    .entry(action.to_owned())
                    .or_default()
                    .insert(sha.to_owned());
            }
        }
    }
    for (action, shas) in &action_shas {
        assert_eq!(
            shas.len(),
            1,
            "{action} has mismatched pinned SHAs across workflows: {shas:?}"
        );
    }

    // website-check.yml replaces Swatinem/rust-cache with ~40 MiB debug binary caching and keeps
    // config_defaults.json after !crates/*/tests/**.
    let (web_text, web) = &workflows["website-check.yml"];
    assert!(!web_text.contains("Swatinem/rust-cache"));
    assert!(web_text.contains("target/debug/markitai"));
    let paths: Vec<&str> = web["on"]["push"]["paths"]
        .as_sequence()
        .unwrap()
        .iter()
        .filter_map(Value::as_str)
        .collect();
    let exclude_tests = paths
        .iter()
        .position(|p| *p == "!crates/*/tests/**")
        .expect("website-check.yml must exclude !crates/*/tests/**");
    let keep_defaults = paths
        .iter()
        .position(|p| *p == "crates/markitai-core/tests/fixtures/config_defaults.json")
        .expect("website-check.yml must keep config_defaults.json");
    assert!(
        keep_defaults > exclude_tests,
        "config_defaults.json must appear after !crates/*/tests/** in paths"
    );

    // Windows build/test workflows include defensive Defender exclusion + LLVM PATH setup.
    for file in ["check.yml", "release.yml", "desktop-web.yml", "native.yml"] {
        let (text, _) = &workflows[file];
        assert!(
            text.contains("Add-MpPreference -ExclusionPath") && text.contains("lld-link.exe"),
            "{file} must configure defensive Windows Defender exclusions and LLVM lld-link PATH"
        );
    }

    // native.yml runs path-scoped PR binding checks and weekly schedule MSRV on ubuntu-24.04 only.
    let (_, native) = &workflows["native.yml"];
    assert!(
        native["on"]["pull_request"]["paths"]
            .as_sequence()
            .is_some()
    );
    assert!(native["on"]["schedule"].as_sequence().is_some());
    let native_if = native["jobs"]["native"]["if"].as_str().unwrap();
    assert!(
        !native_if.contains("schedule"),
        "schedule must not run native matrix: {native_if}"
    );
    let msrv = &native["jobs"]["minimum-rust"];
    assert_eq!(msrv["runs-on"].as_str(), Some("ubuntu-24.04"));
    assert!(msrv["if"].as_str().unwrap().contains("schedule"));
}
