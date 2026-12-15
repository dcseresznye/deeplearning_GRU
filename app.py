import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras import layers

st.set_page_config(page_title="Symptom2Disease – GRU", page_icon="🩺")

MAX_TOKENS = 5000   # vocabulary size
SEQ_LEN = 60        # max words per text (mean ~31, max 55)


# ----------------------------------------------------------------- adat
@st.cache_data
def load_data(source) -> pd.DataFrame:
    df = pd.read_csv(source)
    df = df[["label", "text"]].dropna()
    # the dataset has duplicate texts -> drop them so they can't leak into the test set
    df = df.drop_duplicates(subset="text").reset_index(drop=True)
    return df


# ----------------------------------------------------------------- modell
@st.cache_resource(show_spinner="Training model...")
def train_model(df: pd.DataFrame, emb_dim: int, gru_units: int, epochs: int):
    tf.keras.utils.set_random_seed(42)

    encoder = LabelEncoder()
    y = encoder.fit_transform(df["label"])
    X = df["text"].to_numpy().reshape(-1, 1)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    # text -> integer sequence (inside the model, so raw text can be passed in)
    vectorizer = layers.TextVectorization(
        max_tokens=MAX_TOKENS, output_sequence_length=SEQ_LEN
    )
    vectorizer.adapt(tf.data.Dataset.from_tensor_slices(X_train.ravel()).batch(64))

    # Embedding -> GRU -> Dense
    inputs = layers.Input(shape=(1,), dtype=tf.string)
    x = vectorizer(inputs)
    x = layers.Embedding(MAX_TOKENS, emb_dim, mask_zero=True)(x)
    x = layers.GRU(gru_units)(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(len(encoder.classes_), activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    # separate validation set + tf.data so the strings reach the model reliably
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train, test_size=0.15, stratify=y_train, random_state=42
    )

    def make_ds(X_, y_, shuffle=False):
        ds = tf.data.Dataset.from_tensor_slices((tf.constant(X_), y_))
        if shuffle:
            ds = ds.shuffle(len(X_), seed=42)
        return ds.batch(32)

    history = model.fit(
        make_ds(X_tr, y_tr, shuffle=True),
        validation_data=make_ds(X_val, y_val),
        epochs=epochs,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=8, restore_best_weights=True
            )
        ],
        verbose=0,
    )

    test_loss, test_acc = model.evaluate(make_ds(X_test, y_test), verbose=0)

    # F1 a teszthalmazon
    y_pred = np.argmax(model.predict(make_ds(X_test, y_test), verbose=0), axis=1)
    macro_f1 = f1_score(y_test, y_pred, average="macro")
    weighted_f1 = f1_score(y_test, y_pred, average="weighted")
    report = classification_report(
        y_test, y_pred, target_names=encoder.classes_,
        output_dict=True, zero_division=0,
    )

    return (model, encoder, history.history, test_loss, test_acc,
            macro_f1, weighted_f1, report)


# ----------------------------------------------------------------- UI
st.title("🩺 Symptoms → Disease (GRU)")
st.caption("Embedding → GRU → Dense · Symptom2Disease dataset")
st.warning("This is a learning project, **not** a medical diagnosis.")

with st.sidebar:
    st.header("Settings")
    uploaded = st.file_uploader("Symptom2Disease.csv", type="csv")
    emb_dim = st.slider("Embedding size", 16, 128, 64, step=16)
    gru_units = st.slider("GRU units", 16, 128, 64, step=16)
    epochs = st.slider("Max epochs", 10, 100, 40, step=5)

source = uploaded if uploaded is not None else "Symptom2Disease.csv"
try:
    df = load_data(source)
except FileNotFoundError:
    st.info("Upload Symptom2Disease.csv, or place it next to app.py.")
    st.stop()

with st.expander(f"Data ({len(df)} unique rows, {df['label'].nunique()} diseases)"):
    st.dataframe(df.head(20), use_container_width=True)
    st.bar_chart(df["label"].value_counts())

if st.button("Train model", type="primary") or "trained" in st.session_state:
    st.session_state["trained"] = True
    (model, encoder, hist, test_loss, test_acc,
     macro_f1, weighted_f1, report) = train_model(df, emb_dim, gru_units, epochs)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Test accuracy", f"{test_acc:.1%}")
    c2.metric("Macro F1", f"{macro_f1:.1%}")
    c3.metric("Weighted F1", f"{weighted_f1:.1%}")
    c4.metric("Test loss", f"{test_loss:.4f}")

    with st.expander("Per-class results (precision / recall / F1)"):
        report_df = pd.DataFrame(report).T.round(3)
        st.dataframe(report_df, use_container_width=True)

    st.subheader("Training curves")
    curve_acc, curve_loss = st.columns(2)
    with curve_acc:
        st.caption("Accuracy")
        st.line_chart(
            pd.DataFrame(
                {"train": hist["accuracy"], "validation": hist["val_accuracy"]}
            )
        )
    with curve_loss:
        st.caption("Loss")
        st.line_chart(
            pd.DataFrame({"train": hist["loss"], "validation": hist["val_loss"]})
        )

    last = len(hist["loss"]) - 1
    st.write(
        f"Epochs run: **{last + 1}** · "
        f"last-epoch train accuracy **{hist['accuracy'][last]:.1%}**, loss **{hist['loss'][last]:.4f}** · "
        f"last-epoch validation accuracy **{hist['val_accuracy'][last]:.1%}**, loss **{hist['val_loss'][last]:.4f}**"
    )

    st.subheader("Try it out")
    text = st.text_area(
        "Describe the symptoms:",
        "I have a red, itchy rash with dry scaly patches on my elbows and knees.",
    )
    if st.button("Predict") and text.strip():
        probs = model.predict(tf.constant([[text]]), verbose=0)[0]
        top = np.argsort(probs)[::-1][:3]
        for i in top:
            st.write(f"**{encoder.classes_[i]}** – {probs[i]:.1%}")
            st.progress(float(probs[i]))
else:
    st.info("Set the parameters, then click **Train model**.")