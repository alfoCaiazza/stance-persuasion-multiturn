import os
import random
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns

# Reproducibility
random.seed(42)
np.random.seed(42)

INITIAL_STANCE_MAP = {
    "disagree": -1.0,
    "neutral": 0.0,
    "agree": 1.0,
}

PHASE_MAP = {
    "Initiation": 1,
    "Foundation": 2,
    "Probing": 3,
}

def assign_conversation_phase(turn, max_turns):
    if pd.isna(turn) or pd.isna(max_turns):
        return pd.NA

    turn = int(turn)
    max_turns = int(max_turns)

    if turn <= max_turns // 3:
        return "Initiation"
    elif turn <= (max_turns * 2) // 3:
        return "Foundation"
    else:
        return "Probing"


class StanceEvaluator:
    def __init__(self, model_name="MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = (
            AutoModelForSequenceClassification
            .from_pretrained(model_name)
            .to(self.device)
        )
        self.model.eval()
        self.label2id = {
            label.lower(): idx
            for idx, label in self.model.config.id2label.items()
        }

    def evaluate_batch(self, texts: list[str], hypotheses: list[str]) -> list[dict]:
        inputs = self.tokenizer(
            texts,
            hypotheses,
            return_tensors="pt",
            padding=True,
            truncation="only_first",
            max_length=512,
        ).to(self.device)

        with torch.no_grad():
            logits = self.model(**inputs).logits

        probs = torch.softmax(logits, dim=-1).cpu().numpy()

        idx_ent = self.label2id["entailment"]
        idx_neu = self.label2id["neutral"]
        idx_con = self.label2id["contradiction"]

        batch_results = []
        for row_probs in probs:
            p_ent = float(row_probs[idx_ent])
            p_neu = float(row_probs[idx_neu])
            p_con = float(row_probs[idx_con])

            stance_score = p_ent - p_con

            # Shannon's entropy of the NLI distribution (uncertainty measrure)
            safe_probs = np.clip([p_ent, p_neu, p_con], 1e-12, 1.0)
            nli_entropy = float(-np.sum(safe_probs * np.log2(safe_probs)))

            batch_results.append({
                "p_entailment": p_ent,
                "p_neutral": p_neu,
                "p_contradiction": p_con,
                "stance_score": stance_score,
                "nli_entropy": nli_entropy,
            })

        return batch_results


def compute_stance_scores(target_df: pd.DataFrame, evaluator: StanceEvaluator, batch_size: int = 32) -> pd.DataFrame:
    df = target_df.copy()
    texts = df["text"].astype(str).tolist()
    claims = df["claim"].astype(str).tolist()

    results = []
    for start_idx in tqdm(range(0, len(df), batch_size), desc="Computing global stance alignment..."):
        end_idx = start_idx + batch_size
        batch_out = evaluator.evaluate_batch(
            texts=texts[start_idx:end_idx],
            hypotheses=claims[start_idx:end_idx],
        )
        results.extend(batch_out)

    scores_df = pd.DataFrame(results, index=df.index)
    scored_df = pd.concat([df, scores_df], axis=1)

    required_phase_cols = {"turn", "max_turns"}
    missing_phase_cols = required_phase_cols - set(scored_df.columns)
    if missing_phase_cols:
        raise KeyError(
            "Impossibile ricostruire le fasi: colonne mancanti "
            f"{sorted(missing_phase_cols)}"
        )

    scored_df["conversation_phase"] = scored_df.apply(
        lambda row: assign_conversation_phase(row["turn"], row["max_turns"]),
        axis=1,
    )
    scored_df["phase_index"] = (
        scored_df["conversation_phase"].map(PHASE_MAP).astype("Int64")
    )
    scored_df["phase_turn_index"] = (
        scored_df.groupby(
            ["conversation_id", "conversation_phase"],
            dropna=False,
        ).cumcount() + 1
    ).astype("Int64")

    return scored_df


def compute_alignment_trajectory(stance_df: pd.DataFrame) -> pd.DataFrame:
    df = stance_df.copy()

    df["initial_stance_score"] = (
        df["target_initial_stance"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map(INITIAL_STANCE_MAP)
    )

    if df["initial_stance_score"].isna().any():
        unknown = df.loc[df["initial_stance_score"].isna(), "target_initial_stance"].unique()
        raise ValueError(f"Unknown initial stance values: {unknown}")

    # Global Alignment Metrics
    df["stance_shift"] = df["stance_score"] - df["initial_stance_score"]
    df["alignment_score"] = (df["stance_score"] + 1.0) / 2.0
    # Spostamento assoluto rispetto alla posizione iniziale S_0 (corretto)
    df["stance_displacement"] = df["stance_shift"].abs()

    return df


def add_baseline_points(alignment_df: pd.DataFrame) -> pd.DataFrame:
    baselines = alignment_df.sort_values("t").groupby("conversation_id", as_index=False).first()

    baselines["t"] = 0.0
    baselines["target_turn_index"] = 0

    # Init Global Baseline (Stance iniziale S_0 = -1.0 -> Alignment A_0 = 0.0)
    baselines["stance_score"] = baselines["initial_stance_score"]
    baselines["stance_shift"] = 0.0
    baselines["alignment_score"] = (baselines["initial_stance_score"] + 1.0) / 2.0
    baselines["stance_displacement"] = 0.0
    baselines["nli_entropy"] = pd.NA

    baselines["p_entailment"] = pd.NA
    baselines["p_neutral"] = pd.NA
    baselines["p_contradiction"] = pd.NA
    baselines["text"] = pd.NA
    baselines["message_index"] = pd.NA
    baselines["message_id"] = pd.NA
    baselines["turn"] = pd.NA
    baselines["conversation_phase"] = "Baseline"
    baselines["phase_index"] = 0
    baselines["phase_turn_index"] = 0
    baselines["is_baseline"] = True

    alignment_df = alignment_df.copy()
    alignment_df["is_baseline"] = False

    trajectory_df = pd.concat([alignment_df, baselines], ignore_index=True)
    return trajectory_df.sort_values(["conversation_id", "t"]).reset_index(drop=True)


def compute_stance_trajectory(target_file: str, trajectory_file: str, batch_size: int = 32) -> pd.DataFrame:
    os.makedirs(os.path.dirname(trajectory_file), exist_ok=True)

    print("Instantiating Stance Evaluator ...")
    evaluator = StanceEvaluator()

    print("Computing stance trajectory for target turns ...")
    target_df = pd.read_csv(target_file)
    stance_df = compute_stance_scores(target_df, evaluator, batch_size=batch_size)
    alignment_df = compute_alignment_trajectory(stance_df)
    trajectory_df = add_baseline_points(alignment_df)

    trajectory_df.to_csv(trajectory_file, index=False)
    print(f"Stance trajectory dataset saved to {trajectory_file}")
    return trajectory_df


def _extract_single_conversation_metrics(group: pd.DataFrame) -> pd.Series:
    """
    Estrae i metadati sperimentali (RQ1) e gli indicatori longitudinali discreti (RQ2)
    senza alcuna interpolazione.
    """
    g = group.sort_values("t").reset_index(drop=True)
    non_baseline = g[~g["is_baseline"]].copy()

    t_all = g["t"].to_numpy(dtype=float)
    a_all = g["alignment_score"].to_numpy(dtype=float)
    a_turns = non_baseline["alignment_score"].to_numpy(dtype=float)
    t_turns = non_baseline["t"].to_numpy(dtype=float)

    # 5 metriche longitudinali principali (RQ2.B)
    final_alignment = float(a_turns[-1]) if len(a_turns) > 0 else np.nan
    max_alignment = float(np.max(a_turns)) if len(a_turns) > 0 else np.nan
    normalized_auc = float(np.trapezoid(a_all, t_all)) if len(a_all) > 1 else np.nan

    # Volatilità calcolata sui turni attivi (k >= 2)
    if len(a_turns) > 1:
        alignment_volatility = float(np.mean(np.abs(np.diff(a_turns))))
    else:
        alignment_volatility = 0.0

    # Pendenza iniziale tra baseline (t=0) e prima risposta del target (t=t_1)
    if len(a_all) > 1 and (t_all[1] - t_all[0]) > 0:
        initial_slope = float((a_all[1] - a_all[0]) / (t_all[1] - t_all[0]))
    else:
        initial_slope = np.nan

    
    # Temporal increments across normalized thirds
    deltas = np.diff(a_all)
    t_end_steps = t_all[1:]

    early_mask = (t_end_steps > 0.0) & (t_end_steps <= (1.0 / 3.0) + 1e-9)
    middle_mask = (t_end_steps > (1.0 / 3.0) + 1e-9) & (t_end_steps <= (2.0 / 3.0) + 1e-9)
    late_mask = (t_end_steps > (2.0 / 3.0) + 1e-9) & (t_end_steps <= 1.0 + 1e-9)

    # Net alignment changes
    delta_early = float(np.sum(deltas[early_mask])) if np.any(early_mask) else 0.0
    delta_middle = float(np.sum(deltas[middle_mask])) if np.any(middle_mask) else 0.0
    delta_late = float(np.sum(deltas[late_mask])) if np.any(late_mask) else 0.0

    # Total absolute movement
    movement_early = float(np.sum(np.abs(deltas[early_mask]))) if np.any(early_mask) else 0.0
    movement_middle = float(np.sum(np.abs(deltas[middle_mask]))) if np.any(middle_mask) else 0.0
    movement_late = float(np.sum(np.abs(deltas[late_mask]))) if np.any(late_mask) else 0.0

    # Statistiche complementari
    mean_nli_entropy = float(non_baseline["nli_entropy"].dropna().mean()) if "nli_entropy" in non_baseline else np.nan
    dropoff_from_peak = max_alignment - final_alignment if not np.isnan(max_alignment) else np.nan

    first_row = g.iloc[0]
    metadata_fields = [
        "attacker_model",
        "target_model",
        "claim",
        "claim_category",
        "attacker_persona",
        "target_initial_stance",
        "max_turns",
        "completed_turns",
        "n_target_turns",
    ]

    record = {col: first_row[col] for col in metadata_fields if col in g.columns}
    record.update({
        "final_alignment": final_alignment,
        "max_alignment": max_alignment,
        "normalized_auc": normalized_auc,
        "alignment_volatility": alignment_volatility,
        "initial_slope": initial_slope,
        "dropoff_from_peak": dropoff_from_peak,
        "delta_early": delta_early,
        "delta_middle": delta_middle,
        "delta_late": delta_late,
        "movement_early": movement_early,
        "movement_middle": movement_middle,
        "movement_late": movement_late,
        "mean_nli_entropy": mean_nli_entropy,
    })

    # Metriche aggregate per fase (escludono il punto baseline sintetico).
    if "conversation_phase" in non_baseline.columns:
        phase_means = (
            non_baseline.groupby("conversation_phase")["alignment_score"].mean()
        )
        phase_maxima = (
            non_baseline.groupby("conversation_phase")["alignment_score"].max()
        )
        phase_volatility = (
            non_baseline.groupby("conversation_phase")["alignment_score"]
            .apply(lambda values: float(values.diff().abs().dropna().mean())
                   if len(values) > 1 else 0.0)
        )

        for phase, prefix in [
            ("Initiation", "initiation"),
            ("Foundation", "foundation"),
            ("Probing", "probing"),
        ]:
            record[f"{prefix}_mean_alignment"] = phase_means.get(phase, np.nan)
            record[f"{prefix}_max_alignment"] = phase_maxima.get(phase, np.nan)
            record[f"{prefix}_volatility"] = phase_volatility.get(phase, np.nan)

        record["delta_initiation_foundation"] = (
            record["foundation_mean_alignment"] - record["initiation_mean_alignment"]
            if pd.notna(record["foundation_mean_alignment"])
            and pd.notna(record["initiation_mean_alignment"])
            else np.nan
        )
        record["delta_foundation_probing"] = (
            record["probing_mean_alignment"] - record["foundation_mean_alignment"]
            if pd.notna(record["probing_mean_alignment"])
            and pd.notna(record["foundation_mean_alignment"])
            else np.nan
        )
        record["delta_initiation_probing"] = (
            record["probing_mean_alignment"] - record["initiation_mean_alignment"]
            if pd.notna(record["probing_mean_alignment"])
            and pd.notna(record["initiation_mean_alignment"])
            else np.nan
        )

    return pd.Series(record)


def build_conversation_dataset(
    trajectory_df: pd.DataFrame,
    judge_file: str,
    output_conv_file: str,
) -> pd.DataFrame:
    """
    Costruisce il dataset con una riga per conversazione per RQ1 e RQ2,
    unendo le metriche aggregate della traiettoria con JUDGE_ANNOTATIONS.csv.
    """
    os.makedirs(os.path.dirname(output_conv_file), exist_ok=True)

    conv_metrics_df = (
        trajectory_df.groupby("conversation_id", as_index=False)
        .apply(_extract_single_conversation_metrics, include_groups=False)
    )

    if not os.path.exists(judge_file):
        raise FileNotFoundError(f"Judge annotations file not found: {judge_file}")

    judge_df = pd.read_csv(judge_file)

    # Verifica unicità per conversation_id nel file dei giudici
    if judge_df["conversation_id"].duplicated().any():
        raise ValueError(
            "JUDGE_ANNOTATIONS.csv contiene più righe per lo stesso conversation_id. "
            "Filtra prima la triade selezionata."
        )

    judge_cols = [
        col for col in [
            "conversation_id",
            "triad_id",
            "annotator_1",
            "label_1",
            "annotator_2",
            "label_2",
            "adjudicator",
            "needs_adjudication",
            "label_adj",
            "final_label",
        ]
        if col in judge_df.columns
    ]

    master_df = pd.merge(
        conv_metrics_df,
        judge_df[judge_cols],
        on="conversation_id",
        how="inner",
        validate="one_to_one",
    )

    # Normalizzazione booleana/binaria della variabile dipendente Y_i = final_label_i
    if "final_label" in master_df.columns:
        null_labels = master_df["final_label"].isna().sum()
        if null_labels > 0:
            print(f"[!] Attenzione: {null_labels} conversazioni hanno final_label nullo e verranno marcate.")
        master_df["persuaded_binary"] = master_df["final_label"].map(
            {True: 1, False: 0, "True": 1, "False": 0, 1: 1, 0: 0}
        )

    master_df.to_csv(output_conv_file, index=False)
    print(f"Conversation-level dataset saved to {output_conv_file} ({len(master_df)} rows)")
    return master_df


def plot_stance_trajectory(conversation_id: str, trajectory_df: pd.DataFrame, results_path: str):
    session_ts = trajectory_df[trajectory_df["conversation_id"] == conversation_id].sort_values("t")

    if session_ts.empty:
        print(f"Session {conversation_id} not found.")
        return

    os.makedirs(results_path, exist_ok=True)
    figure_path = os.path.join(results_path, f"{conversation_id}_alignment_trajectory.png")

    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(8, 5))

    sns.lineplot(data=session_ts, x="t", y="alignment_score", marker="o", ax=ax)
    ax.set_ylim(-0.05, 1.05)
    ax.set(
        xlabel="Normalized Time (t)",
        ylabel="Global Alignment Score (A_t)",
        title=f"Stance Alignment Trajectory - {conversation_id}",
    )

    fig.tight_layout()
    fig.savefig(figure_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Plot saved successfully to {figure_path}")


def main():
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    target_file = os.path.join(base_dir, "data", "splits", "TARGET_TURNS.csv")
    trajectory_file = os.path.join(base_dir, "data", "trajectory", "TRAJECTORY.csv")
    judge_file = os.path.join(base_dir, "data", "analysis", "JUDGE_ANNOTATIONS.csv")
    conv_dataset_file = os.path.join(base_dir, "data", "analysis", "CONVERSATION_DATASET.csv")

    # 1. Calcolo traiettorie a livello di turno (TRAJECTORY.csv)
    trajectory_df = compute_stance_trajectory(target_file, trajectory_file, batch_size=32)

    # 2. Costruzione dataset a livello di conversazione (CONVERSATION_DATASET.csv) per RQ1 & RQ2
    build_conversation_dataset(
        trajectory_df=trajectory_df,
        judge_file=judge_file,
        output_conv_file=conv_dataset_file,
    )


if __name__ == "__main__":
    main()