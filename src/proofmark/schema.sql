-- Proofmark schema v1. Applied once by db.py, inside a transaction.

-- One row per VERSION of a dataset or eval.yaml. Rows are never edited.
CREATE TABLE suites (
  id           INTEGER PRIMARY KEY,
  kind         TEXT NOT NULL CHECK (kind IN ('dataset','skill')),
  name         TEXT NOT NULL,
  version      INTEGER NOT NULL,
  content_hash TEXT NOT NULL,
  spec_json    TEXT NOT NULL CHECK (json_valid(spec_json)),
  created_at   TEXT NOT NULL,
  UNIQUE (kind, name, version)
);

CREATE TABLE runs (
  id          TEXT PRIMARY KEY,
  suite_id    INTEGER NOT NULL REFERENCES suites(id),
  status      TEXT NOT NULL CHECK (status IN
                ('queued','running','completed','failed','interrupted')),
  base_url    TEXT NOT NULL,
  model       TEXT NOT NULL,
  config_json TEXT NOT NULL CHECK (json_valid(config_json)), -- temperature, seed, trials, stages
  skill_path  TEXT,             -- these three are NULL for dataset runs
  skill_hash  TEXT,             -- hash of the skill folder, minus evals/
  skill_md    TEXT,             -- exact SKILL.md text that was tested
  error       TEXT,             -- why the run itself broke, if it did
  created_at   TEXT NOT NULL,
  heartbeat_at TEXT NOT NULL,   -- refreshed while alive; goes stale after a crash
  finished_at  TEXT
);

-- One row per case x arm x trial.
CREATE TABLE results (
  id                INTEGER PRIMARY KEY,
  run_id            TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
  case_id           TEXT NOT NULL,
  case_hash         TEXT NOT NULL,   -- lets diff spot an edited case
  stage             TEXT NOT NULL CHECK (stage IN ('dataset','trigger','task')),
  arm               TEXT NOT NULL CHECK (arm IN ('single','with_skill','baseline')),
  trial             INTEGER NOT NULL,
  status            TEXT NOT NULL CHECK (status IN ('passed','failed','error')),
  triggered         INTEGER CHECK (triggered IN (0,1)),  -- trigger stage only
  output_text       TEXT,
  latency_ms        REAL,
  prompt_tokens     INTEGER,
  completion_tokens INTEGER,
  error             TEXT,
  UNIQUE (run_id, case_id, arm, trial)
);

CREATE TABLE check_results (
  result_id INTEGER NOT NULL REFERENCES results(id) ON DELETE CASCADE,
  idx       INTEGER NOT NULL,        -- position in the case's checks list
  type      TEXT NOT NULL,
  category  TEXT NOT NULL CHECK (category IN ('outcome','process')),
  passed    INTEGER NOT NULL CHECK (passed IN (0,1)),
  detail    TEXT,                    -- "expected X, got Y"
  PRIMARY KEY (result_id, idx)
);

-- Step-by-step record of one trial.
CREATE TABLE trace_events (
  result_id    INTEGER NOT NULL REFERENCES results(id) ON DELETE CASCADE,
  seq          INTEGER NOT NULL,
  kind         TEXT NOT NULL CHECK (kind IN
                 ('model_response','tool_call','tool_result','file_change','violation')),
  name         TEXT,                 -- tool name or file path
  payload_json TEXT NOT NULL CHECK (json_valid(payload_json)),
  latency_ms   REAL,
  PRIMARY KEY (result_id, seq)
);

-- Stage 1 output.
CREATE TABLE static_findings (
  id       INTEGER PRIMARY KEY,
  run_id   TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
  code     TEXT NOT NULL,            -- e.g. 'missing_file', 'over_token_budget'
  severity TEXT NOT NULL CHECK (severity IN ('error','warning')),
  message  TEXT NOT NULL,
  location TEXT
);

CREATE INDEX idx_runs_suite ON runs(suite_id, created_at);
