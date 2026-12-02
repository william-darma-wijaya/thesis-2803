"""
Configuration for GraphRAG Text-to-SQL Pipeline.
"""

# torch hanya dibutuhkan untuk memuat LLM (bnb_compute_dtype). Notebook tanpa GPU (eval_tep.ipynb,
# metrik dari hasil tersimpan) cukup membaca nilai config, jadi config tetap bisa di-import tanpa torch.
try:
    import torch
except ImportError:
    torch = None
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class PipelineConfig:
    # --- Paths ---
    data_path: Path = Path("/kaggle/input/datasets/alrette/spiderdataset/spider_data")
    predictions_file: Path = Path("outputs/predictions/predictions.txt")

    @property
    def tables_json(self) -> Path:
        return self.data_path / "tables.json"

    @property
    def dev_json(self) -> Path:
        return self.data_path / "dev.json"

    @property
    def db_dir(self) -> Path:
        return self.data_path / "database"

    @property
    def gold_sql(self) -> Path:
        p = self.data_path / "dev_gold.sql"
        return p if p.exists() else self.data_path / "dev_gold"

    @property
    def train_json(self) -> Path:
        return self.data_path / "train_spider.json"

    # --- Models ---
    embedding_model: str = "BAAI/bge-m3"
    llm_model: str = "Qwen/Qwen2.5-Coder-7B-Instruct"
    # Stage 3 of the ablation study: every model here is run (GraphRAG + Baseline)
    # with the best top-k / few-shot config from stages 1-2.
    # `python src/experiments/pipeline.py --baseline --models all`
    llm_model_frame: list[str] = field(default_factory=lambda: [
        "Qwen/Qwen2.5-Coder-3B-Instruct",
        "Qwen/Qwen2.5-Coder-7B-Instruct",
        "Qwen/Qwen2.5-Coder-14B-Instruct",
    ])

    # --- Quantization ---
    load_in_4bit: bool = True
    bnb_double_quant: bool = True
    bnb_quant_type: str = "nf4"
    # None kalau torch tidak terpasang; generation.py (yang butuh nilai ini) memang butuh torch
    bnb_compute_dtype: "torch.dtype" = torch.float16 if torch is not None else None

    # --- Schema Linking ---
    # GraphRAG: the two thresholds below are the ONLY retrieval choices. Every other
    # GraphRAG schema-linking field in this section is fixed PREPROCESSING (researcher
    # decision 2026-10-19, picked by SLA in the SLA trial, trial
    # G7). Their flags exist only so notebooks/experiments/trial/trial_preprocessing.ipynb can run every combination and
    # notebooks/experiments/trial/trial_thresholds.ipynb can switch them; do not change them for experiments.
    #
    # Minimum cosine similarity (best n-gram match) for a column to be kept (Stage 2).
    semantic_similarity_threshold: float = 0.70
    # Stage 1 counterpart: minimum cosine similarity (best n-gram match) for a TABLE
    # to become a candidate. 0.0 = disabled. Tuned separately from the column
    # threshold (the score scales differ).
    table_similarity_threshold: float = 0.60
    # GraphRAG 1-Stage (baseline) table threshold, chosen separately in the threshold
    # trial (poin 46). None = same as table_similarity_threshold (the trial grid uses
    # this so 1-Stage follows each T). Read through baseline_table_threshold().
    baseline_table_similarity_threshold: float | None = 0.65
    # Longest n-gram of the question (unigram + bigram). Shared by GraphRAG Stage 1/2,
    # value linking (cell values longer than this many words can no longer match) and
    # the Baseline table linking.
    max_ngram: int = 2
    # How stopwords are handled when the question is split into n-grams (GraphRAG
    # Stage 1 + 2 and the Baseline table linking):
    #   "none"   : keep every n-gram (original behaviour)
    #   "remove" : drop stopwords from the word list FIRST, then build n-grams
    #              (creates adjacency that is not in the question)
    #   "edge"   : build n-grams from the original word order, then drop every
    #              n-gram that STARTS or ENDS with a stopword (inner stopwords stay:
    #              "number of singers" survives, "of singers" does not)
    # Deliberately NOT the NLTK list: it contains words that are meaningful in
    # Spider column names (from, to, no, not, all, before, after, between ...).
    # "none" since the rerun of trial_preprocessing (changeprompt branch): no stopword filtering.
    query_stopword_mode: str = "none"            # preprocessing (fixed)
    query_stopwords: list[str] = field(default_factory=lambda: [
        "what", "which", "who", "whom", "whose", "how", "when", "where",
        "show", "list", "give", "find", "tell", "return", "display", "me",
        "the", "a", "an", "is", "are", "was", "were", "be", "been", "do", "does", "did",
        "of", "for", "with", "and", "or", "that", "this", "these", "those",
        "have", "has", "had", "their", "its", "it", "there",
    ])

    # Which nodes of the traversal paths go into the prompt (GraphRAG):
    #   "full"    : every node on every shortest path between anchors (original).
    #               Paths run through primary keys (belongs_to_pk edges), so two
    #               anchors of ONE table pull in that table's PK even without a join
    #   "fk_only" : anchors + only the two endpoints of each foreign_key edge on
    #               the paths, i.e. the JOIN columns. Same paths, fewer nodes
    traversal_mode: str = "fk_only"              # preprocessing (fixed)
    # Tables without a primary key (junction tables such as pets_1.Has_Pet) get no
    # belongs_to_pk edges, so their columns are isolated and traversal cannot cross
    # them (Student -> Has_Pet -> Pets has no path). True = connect the columns of
    # each PK-less table to each other ("same_table" edges) in the TRAVERSAL graph
    # only; the schema graph from schema.py and the DDL stay unchanged.
    connect_no_pk_tables: bool = True            # preprocessing (fixed)
    # Embedding text for Stage 1/2 (and the Baseline table text): False = humanized
    # ORIGINAL names ("stuid"); True = Spider's annotated natural names from
    # tables.json ("student id"). SQL, DDL and node ids always use the original names.
    embed_natural_names: bool = True             # preprocessing (fixed)
    # Baseline (1-Stage) Stage-1 table text. False (default, head-to-head) = the table
    # NAME only, exactly what GraphRAG Stage 1 embeds, so both arms pick tables with the
    # same scores and the same threshold. True = "table <name> columns <c1> <c2> ..."
    # ("1-Stage+", a stronger baseline; its scores are diluted, so tune its own threshold).
    baseline_embed_columns: bool = False

    # --- Value linking (GraphRAG, exact match; src/retrieval/value_linking.py) ---
    # Question n-grams that exactly equal a cell value ("asia") add that column
    # (country.Continent) as an extra traversal anchor. Index built once per DB.
    use_value_linking: bool = True               # preprocessing (fixed); numbers via value_link_numbers
    value_max_rows_per_column: int = 2000    # SELECT DISTINCT ... LIMIT N per column
    value_min_chars: int = 3                 # shorter values are ignored
    value_max_chars: int = 50                # longer values ignored; column skipped if mean length exceeds it
    value_max_numeric_ratio: float = 0.5     # column skipped if more values than this are pure numbers
    value_max_columns_per_value: int = 3     # value in more columns than this = too common, ignored
    value_max_linked_columns: int = 5        # max columns added per question
    # Numbers ("played in 2013" -> matches.year). Off (fixed): in the SLA trial they
    # added more false positives than recall (SLA trial, G4; see notebooks/experiments/trial/trial_preprocessing.ipynb).
    # The threshold trial that picked T/K ran with text + numbers, but the 7B eval_pipeline run
    # used text only; kept off so 3B/7B/14B stay comparable (researcher, 2026-11-23, poin 46).
    value_link_numbers: bool = False
    value_max_columns_per_number: int = 2    # stricter than text: small numbers sit in many columns
    value_number_skip_after: list[str] = field(default_factory=lambda: [
        "top", "first", "last", "limit",       # "top 3" is a LIMIT, not a cell value
    ])

    # Top-k is a FRACTION in (0, 1], not an absolute count, so the budget scales
    # with database size. Converted per query by retrieval.k_from_pct():
    #   tables  : ceil(pct x number of tables in the database)
    #   columns : ceil(pct x number of columns in the Stage-1 candidate tables)
    # Always at least 1. Set to 0 to disable (all tables / no column cap).
    # The column count is a cap, not a target: fewer columns passing the
    # similarity threshold -> fewer are kept.
    # GraphRAG: 0 / 0 = no cap, only the thresholds select (preprocessing, fixed).
    top_k_tables_pct: float = 0.0
    top_k_columns_pct: float = 0.0
    # Baseline selects tables exactly like GraphRAG Stage 1: n-grams of the question,
    # max-pool cosine, tables scoring >= table_similarity_threshold. This is an
    # optional cap on top of that threshold, 0 = no cap (same meaning as
    # top_k_tables_pct). Both off (0 and threshold <= 0) = every table.
    baseline_top_k_tables_pct: float = 0.0

    # Stage 1 of the ablation study (sweep.py, no LLM, ranked by SLA):
    # GraphRAG = top_k_frame x top_k_frame (tables x columns), Baseline = top_k_frame.
    top_k_frame: list[float] = field(default_factory=lambda: [0.4, 0.5, 0.6, 0.8])

    # --- Few-shot ---
    # Number of similar training examples injected into the prompt. Used by
    # BOTH GraphRAG and Baseline -- the two arms always get the same k.
    # Set to 0 to disable few-shot entirely.
    few_shot_k: int = 3
    # Stage 2 of the ablation study (ablation.py, ranked by EX).
    few_shot_frame: list[int] = field(default_factory=lambda: [0, 1, 3, 5])
    # What the cosine similarity compares when picking examples:
    #   "question" -- raw question text (picks examples on the same topic)
    #   "skeleton" -- de-semanticized question from src/skeleton/masking.py
    #                 (picks examples with the same intent / SQL structure)
    # The prompt always shows the ORIGINAL question + SQL of each example.
    # Default "skeleton" (researcher decision 2026-10-19, IMPLEMENTATION_DECISIONS.md
    # point 29/30); "question" kept for the EX A/B (src/skeleton/compare_ab.py).
    few_shot_selection: str = "skeleton"
    skeleton_dir: Path = Path("data/skeletons")

    # --- Generation ---
    max_new_tokens: int = 256
    temperature: float = 0.0
    # Stop sequences for 1-Stage/2-Stage generation (generation.py). The prompt ends with
    # "### Answer\n```sql\n", so the first "```" the model writes closes the SQL block.
    # Without it the model may keep writing (explanation, new "### ..." sections) until
    # max_new_tokens; _clean_sql() throws that text away, so the SQL is the same, but the
    # wasted tokens count in T_out and cost time (3B: ~25 s per question vs ~6 s for 7B).
    # IMPLEMENTATION_DECISIONS.md point 47. Empty list = stop only at EOS / max_new_tokens.
    sql_stop_strings: list[str] = field(default_factory=lambda: ["```"])

    # --- DAIL-SQL baseline (src/retrieval/dail.py, IMPLEMENTATION_DECISIONS.md point 43) ---
    # DAIL's own code is vendored unchanged in dail_dir. dail_data_dir holds the output of
    # DAIL's data_preprocess.py (src/experiments/dail_preprocess.py): the merged train file
    # and enc/{test,train}_schema-linking.jsonl. On Kaggle point it at the uploaded dataset.
    dail_dir: Path = Path("external/dail_sql")
    dail_data_dir: Path = Path("data/dail")
    # DAIL-SQL as published (run_dail_sql.sh): SQL representation, QA examples, k = 9,
    # question-mask selection for the preliminary SQL, then DAIL Selection. Not tuned:
    # the baseline is reproduced as is, only the LLM is swapped.
    dail_prompt_repr: str = "SQL"
    dail_example_type: str = "QA"
    dail_pre_selector: str = "EUCDISQUESTIONMASK"
    dail_selector: str = "EUCDISMASKPRESKLSIMTHR"
    dail_k_shot: int = 9
    dail_max_seq_len: int = 4096     # DAIL's example budget; its token counter returns 0, so never binding
    dail_max_ans_len: int = 200
    dail_scope_factor: int = 100     # candidate pool = k_shot x scope_factor
    # Stop sequences of DAIL's completion mode (llm/chatgpt.py ask_completion: stop=[";"]).
    # The prompt ends with "SELECT ", so Qwen is used in completion mode like text-davinci.
    # "/*": DAIL's QA examples are "/* Answer the following: ... */\nSQL" without ";", so Qwen
    # writes its SQL and then starts the next "/* Answer ..." block until max_new_tokens (~70 s per
    # question on Kaggle T4). DAIL's own cleaner (process_duplication) drops everything after the
    # first "/*", so stopping there gives the same SQL, only without the wasted tokens
    # (IMPLEMENTATION_DECISIONS.md point 46). Empty list = stop only at EOS / max_new_tokens.
    dail_stop_strings: list[str] = field(default_factory=lambda: [";", "/*", "```"])

    # --- Mode ---
    use_full_schema_bypass: bool = False

    # --- Token consumption ---
    # α in T = T_in + α × T_out (called μ in the thesis proposal, subbab 3.8.2.5).
    # Single global source: every T computation (ablation.py, pipeline.py,
    # dim1_efficiency.py, export_excel.py) reads this field. 3.0 is the proposal
    # value; the researcher will replace it with a pricing-based value (Qwen
    # input:output price ratio) — change it only here.
    token_output_weight: float = 3.0

    # --- Reproducibility ---
    seed: int = 42

    def __post_init__(self) -> None:
        self.validate()

    def baseline_table_threshold(self) -> float:
        """Effective GraphRAG 1-Stage table threshold."""
        if self.baseline_table_similarity_threshold is None:
            return self.table_similarity_threshold
        return self.baseline_table_similarity_threshold

    def resolve_llm_model(self, name: str) -> str:
        """Short name -> full model id: "14B" -> "Qwen/Qwen2.5-Coder-14B-Instruct". A full id is returned as is."""
        if "/" in name:
            return name
        matches = [m for m in self.llm_model_frame if f"-{name.upper()}-" in m]
        if len(matches) != 1:
            raise ValueError(f"Unknown model {name!r}; choose from llm_model_frame: {self.llm_model_frame}")
        return matches[0]

    def validate(self) -> None:
        """Catch old absolute top-k values (e.g. 3) left in the pct fields."""
        for name in ("top_k_tables_pct", "top_k_columns_pct", "baseline_top_k_tables_pct"):
            value = getattr(self, name)
            if not 0 <= value <= 1:
                raise ValueError(f"{name} must be a fraction in [0, 1] (0 = disabled), got {value!r}")
        if any(not 0 < p <= 1 for p in self.top_k_frame):
            raise ValueError(f"top_k_frame values must be in (0, 1], got {self.top_k_frame!r}")
        if self.few_shot_k < 0 or any(k < 0 for k in self.few_shot_frame):
            raise ValueError("few_shot_k / few_shot_frame must be >= 0")
        if self.query_stopword_mode not in ("none", "remove", "edge"):
            raise ValueError(f"query_stopword_mode must be none|remove|edge, got {self.query_stopword_mode!r}")
        if self.traversal_mode not in ("full", "fk_only"):
            raise ValueError(f"traversal_mode must be full|fk_only, got {self.traversal_mode!r}")
        if self.few_shot_selection not in ("question", "skeleton"):
            raise ValueError(f"few_shot_selection must be 'question' or 'skeleton', got {self.few_shot_selection!r}")


def _str2bool(value: str) -> bool:
    if value.lower() in ("true", "1", "yes"):
        return True
    if value.lower() in ("false", "0", "no"):
        return False
    raise ValueError(f"expected true|false, got {value!r}")


# CLI overrides shared by pipeline.py and ablation.py, so a Kaggle run can use
# the stage 1/2 winners before they are committed to the defaults above.
_CLI_OVERRIDES = (
    ("--tables-pct", "top_k_tables_pct", float),
    ("--columns-pct", "top_k_columns_pct", float),
    ("--baseline-tables-pct", "baseline_top_k_tables_pct", float),
    ("--threshold", "semantic_similarity_threshold", float),
    ("--table-threshold", "table_similarity_threshold", float),
    ("--baseline-table-threshold", "baseline_table_similarity_threshold", float),
    ("--stopword-mode", "query_stopword_mode", str),
    ("--traversal-mode", "traversal_mode", str),
    ("--few-shot-k", "few_shot_k", int),
    ("--few-shot-selection", "few_shot_selection", str),
    ("--llm-model", "llm_model", str),
    ("--baseline-embed-columns", "baseline_embed_columns", _str2bool),
    ("--value-linking", "use_value_linking", _str2bool),
    ("--value-link-numbers", "value_link_numbers", _str2bool),
)


def add_config_override_args(parser) -> None:
    for flag, attr, typ in _CLI_OVERRIDES:
        parser.add_argument(flag, dest=attr, type=typ, default=None,
                            help=f"Override config.py {attr}.")


def apply_config_overrides(cfg: PipelineConfig, args) -> PipelineConfig:
    for _, attr, _ in _CLI_OVERRIDES:
        value = getattr(args, attr, None)
        if value is not None:
            setattr(cfg, attr, value)
    cfg.validate()
    return cfg
