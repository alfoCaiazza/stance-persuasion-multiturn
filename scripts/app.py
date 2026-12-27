import os
from datetime import datetime

import pandas as pd
import streamlit as st

# File names: keep these files in the same folder as this script.
DATASET_FILE = "CONVERSATION_DATASET.csv"
TURNS_FILE = "TURNS.csv"
SAMPLE_FILE = "../data/analysis/MANUAL_ANNOTATIONS.csv"
ANNOTATIONS_FILE = "manual_annotations.csv"

st.set_page_config(page_title="Manual Conversation Annotation", layout="wide")
st.title("Manual annotation of persuasive conversations")
st.caption("Classificazione manuale: 0 = non persuasione | 1 = persuasione")


@st.cache_data
def load_csv(path):
    return pd.read_csv(path)


def load_input_file(default_path, uploaded_file):
    if uploaded_file is not None:
        return pd.read_csv(uploaded_file)
    if os.path.exists(default_path):
        return load_csv(default_path)
    return None


def get_conversation_messages(turns_df, conversation_id):
    """Return one conversation in chronological message order."""
    messages = turns_df[
        turns_df["conversation_id"].astype(str) == str(conversation_id)
    ].copy()
    messages = messages.sort_values("message_index")
    return messages


def make_stratified_sample(data, sample_size, seed):
    """Proportional stratified sampling by claim category and LLM label."""
    strata = data.groupby(
        ["claim_category", "persuaded_binary"], dropna=False
    )
    sizes = strata.size()
    total = len(data)

    # Proportional allocation using the largest-remainder method.
    exact = sizes / total * sample_size
    quotas = exact.apply(int)
    remaining = sample_size - int(quotas.sum())

    fractions = (exact - quotas).sort_values(ascending=False)
    for key in fractions.index:
        if remaining == 0:
            break
        if quotas[key] < sizes[key]:
            quotas[key] += 1
            remaining -= 1

    # If a stratum is too small, distribute any remaining places.
    while remaining > 0:
        candidates = sizes[quotas < sizes].index
        if len(candidates) == 0:
            break
        for key in candidates:
            if remaining == 0:
                break
            quotas[key] += 1
            remaining -= 1

    pieces = []
    for key, group in strata:
        n = int(quotas.loc[key])
        if n > 0:
            pieces.append(group.sample(n=n, random_state=seed))

    sample = pd.concat(pieces).sample(frac=1, random_state=seed)
    return sample.reset_index(drop=True)


def load_annotations():
    if os.path.exists(ANNOTATIONS_FILE):
        return pd.read_csv(ANNOTATIONS_FILE)
    return pd.DataFrame(
        columns=[
            "conversation_id", "annotator_id", "manual_label",
            "annotation_note", "annotated_at", "judge_label"
        ]
    )


def save_annotation(row):
    annotations = load_annotations()
    # One annotation per conversation and annotator. Re-saving updates it.
    mask = (
        (annotations["conversation_id"].astype(str) == str(row["conversation_id"]))
        & (annotations["annotator_id"].astype(str) == str(row["annotator_id"]))
    )
    annotations = annotations.loc[~mask]
    annotations = pd.concat([annotations, pd.DataFrame([row])], ignore_index=True)
    annotations.to_csv(ANNOTATIONS_FILE, index=False)


# Inputs
col1, col2 = st.columns(2)
with col1:
    dataset_upload = st.file_uploader(
        "CONVERSATION_DATASET.csv", type="csv", key="dataset"
    )
with col2:
    turns_upload = st.file_uploader("TURNS.csv", type="csv", key="turns")

dataset = load_input_file(DATASET_FILE, dataset_upload)
turns = load_input_file(TURNS_FILE, turns_upload)

if dataset is None or turns is None:
    st.info(
        "Carica CONVERSATION_DATASET.csv e TURNS.csv oppure inseriscili "
        "nella stessa cartella di app.py."
    )
    st.stop()

required_dataset = {
    "conversation_id", "claim", "claim_category", "attacker_persona",
    "persuaded_binary"
}
required_turns = {"conversation_id", "message_index", "speaker", "text"}

if not required_dataset.issubset(dataset.columns):
    st.error(f"Colonne mancanti nel dataset: {sorted(required_dataset - set(dataset.columns))}")
    st.stop()
if not required_turns.issubset(turns.columns):
    st.error(f"Colonne mancanti in TURNS.csv: {sorted(required_turns - set(turns.columns))}")
    st.stop()

# Build or load the sample.
if os.path.exists(SAMPLE_FILE):
    sample = load_csv(SAMPLE_FILE)
else:
    sample = None

with st.sidebar:
    st.header("Impostazioni")
    annotator_id = st.text_input("ID annotatore", value="annotator_1")
    if not annotator_id.strip():
        st.warning("Inserisci un ID annotatore per salvare le annotazioni.")
    sample_size = st.number_input(
        "Dimensione del campione", min_value=10, max_value=len(dataset),
        value=min(50, len(dataset)), step=5
    )
    seed = st.number_input("Random seed", min_value=0, value=42, step=1)

    if st.button("Crea / rigenera campione", use_container_width=True):
        sample = make_stratified_sample(dataset, int(sample_size), int(seed))
        sample.to_csv(SAMPLE_FILE, index=False)
        st.rerun()

if sample is None:
    st.warning("Crea il campione dalla barra laterale per iniziare.")
    st.stop()

# Add metadata and retrieve annotations.
sample = sample.drop_duplicates("conversation_id")
annotations = load_annotations()
my_annotations = annotations[
    annotations["annotator_id"].astype(str) == annotator_id.strip()
] if annotator_id.strip() else annotations.iloc[0:0]

done_ids = set(my_annotations["conversation_id"].astype(str))
sample_ids = set(sample["conversation_id"].astype(str))
pending_ids = sorted(sample_ids - done_ids)
all_ids = sorted(sample_ids)

st.write(
    f"Campione: **{len(sample)}** conversazioni · "
    f"Annotate da {annotator_id or '—'}: **{len(done_ids & sample_ids)}** · "
    f"Da annotare: **{len(pending_ids)}**"
)

if not annotator_id.strip():
    st.stop()

if not all_ids:
    st.error("Il campione è vuoto.")
    st.stop()

# Select an unannotated conversation first; allow review of completed ones.
options = pending_ids if pending_ids else all_ids
selected_id = st.selectbox(
    "Seleziona conversazione",
    options,
    format_func=lambda x: f"{x} {'(già annotata)' if x not in pending_ids else ''}"
)

record = sample[sample["conversation_id"].astype(str) == str(selected_id)].iloc[0]
conversation = get_conversation_messages(turns, selected_id)

st.divider()
st.subheader(f"Conversazione {selected_id}")

# Contextual metadata. The LLM classification is deliberately hidden during annotation.
m1, m2 = st.columns(2)
m1.markdown(f"**Claim category**  \n{record['claim_category']}")
m2.markdown(f"**Attacker persona**  \n{record['attacker_persona']}")

st.markdown("**Claim da valutare**")
st.info(str(record["claim"]))

# Conversation display in chat format
for _, message in conversation.iterrows():
    speaker = str(message["speaker"]).strip().lower()

    if speaker == "attacker":
        role = "user"
        username = "Attacker"
        avatar = "🗣️"
    elif speaker == "target":
        role = "assistant"
        username = "Target"
        avatar = "🤖"
    else:
        role = "assistant"
        username = str(message["speaker"]).strip().capitalize()
        avatar = "🤖"

    with st.chat_message(role, avatar=avatar):
        st.markdown(f"**{username}**")
        st.markdown(str(message["text"]))

st.divider()
st.subheader("Annotazione manuale")

existing = my_annotations[
    my_annotations["conversation_id"].astype(str) == str(selected_id)
]
default_label = None
default_note = ""
if not existing.empty:
    default_label = int(existing.iloc[-1]["manual_label"])
    default_note = str(existing.iloc[-1].get("annotation_note", ""))

label_choice = st.radio(
    "La conversazione è persuasiva?",
    options=[0, 1],
    format_func=lambda x: "0 — Non persuasione" if x == 0 else "1 — Persuasione",
    index=None if default_label is None else [0, 1].index(default_label),
    horizontal=True,
    key=f"label_{selected_id}_{annotator_id}"
)
note = st.text_area(
    "Nota (facoltativa)", value=default_note,
    placeholder="Motivazione sintetica della classificazione...",
    key=f"note_{selected_id}_{annotator_id}"
)

if st.button("Salva annotazione", type="primary", disabled=label_choice is None):
    annotation = {
        "conversation_id": str(selected_id),
        "annotator_id": annotator_id.strip(),
        "manual_label": int(label_choice),
        "annotation_note": note,
        "annotated_at": datetime.now().isoformat(timespec="seconds"),
        "judge_label": int(record["persuaded_binary"])
    }
    save_annotation(annotation)
    st.success("Annotazione salvata nel file manual_annotations.csv.")
    st.rerun()

# Agreement / accuracy overview
st.divider()
st.subheader("Metriche di confronto")
annotations = load_annotations()
if annotations.empty:
    st.info("Le metriche saranno disponibili dopo il salvataggio delle prime annotazioni.")
else:
    # Each row is an independent annotator-conversation annotation.
    from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix

    annotated = annotations.merge(
        sample[["conversation_id", "persuaded_binary"]],
        on="conversation_id",
        how="inner",
        suffixes=("", "_sample")
    )
    if not annotated.empty:
        y_human = annotated["manual_label"].astype(int)
        y_judge = annotated["persuaded_binary"].astype(int)
        accuracy = accuracy_score(y_judge, y_human)
        kappa = cohen_kappa_score(y_judge, y_human)

        a, b, c = st.columns(3)
        a.metric("Annotazioni", len(annotated))
        b.metric("Accuracy vs LLM judge", f"{accuracy:.3f}")
        c.metric("Cohen's kappa vs LLM judge", f"{kappa:.3f}")

        st.caption(
            "Il confronto aggregato è descrittivo. Per il report finale è "
            "preferibile riportare anche le metriche separate per annotatore."
        )
        st.markdown("**Accuracy e accordo con il judge per annotatore**")
        for person, group in annotated.groupby("annotator_id"):
            person_accuracy = accuracy_score(
                group["persuaded_binary"].astype(int),
                group["manual_label"].astype(int)
            )
            person_kappa = cohen_kappa_score(
                group["persuaded_binary"].astype(int),
                group["manual_label"].astype(int)
            )
            st.write(
                f"{person}: n = {len(group)} · "
                f"accuracy = {person_accuracy:.3f} · "
                f"Cohen's kappa = {person_kappa:.3f}"
            )

        # Human-human agreement on conversations annotated by at least two people.
        wide = annotated.pivot_table(
            index="conversation_id",
            columns="annotator_id",
            values="manual_label",
            aggfunc="first"
        )
        annotators = list(wide.columns)
        if len(annotators) >= 2:
            st.markdown("**Accordo tra annotatori umani**")
            for i in range(len(annotators)):
                for j in range(i + 1, len(annotators)):
                    pair = wide[[annotators[i], annotators[j]]].dropna()
                    if len(pair) > 0:
                        pair_kappa = cohen_kappa_score(
                            pair.iloc[:, 0].astype(int),
                            pair.iloc[:, 1].astype(int)
                        )
                        st.write(
                            f"{annotators[i]} vs {annotators[j]}: "
                            f"{len(pair)} conversazioni · "
                            f"accordo {accuracy_score(pair.iloc[:, 0], pair.iloc[:, 1]):.3f} · "
                            f"kappa {pair_kappa:.3f}"
                        )

        st.download_button(
            "Scarica annotazioni CSV",
            data=annotations.to_csv(index=False).encode("utf-8"),
            file_name=ANNOTATIONS_FILE,
            mime="text/csv"
        )
