import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras import layers

st.set_page_config(page_title="Symptom2Disease – GRU", page_icon="🩺")

MAX_TOKENS = 5000   # szótár mérete
SEQ_LEN = 60        # max szószám egy szövegben (az átlag ~31, a max 55)


# ----------------------------------------------------------------- adat
@st.cache_data
def load_data(source) -> pd.DataFrame:
    df = pd.read_csv(source)
    df = df[["label", "text"]].dropna()
    # a datasetben vannak duplikált szövegek -> kivesszük, hogy ne szivárogjon a teszthalmazba
    df = df.drop_duplicates(subset="text").reset_index(drop=True)
    return df


# ----------------------------------------------------------------- modell
@st.cache_resource(show_spinner="Modell tanítása...")
def train_model(df: pd.DataFrame, emb_dim: int, gru_units: int, epochs: int):
    tf.keras.utils.set_random_seed(42)

    encoder = LabelEncoder()
    y = encoder.fit_transform(df["label"])
    X = df["text"].to_numpy().reshape(-1, 1)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    # szöveg -> számsorozat (a modellen belül van, így nyers szöveget lehet neki adni)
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

    # külön validációs halmaz + tf.data: így a sztringek biztosan jól jutnak a modellhez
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
    return model, encoder, history.history, test_acc


# ----------------------------------------------------------------- UI
st.title("🩺 Tünetek → betegség (GRU)")
st.caption("Embedding → GRU → Dense · Symptom2Disease dataset")
st.warning("Ez egy tanulási projekt, **nem** orvosi diagnózis.")

with st.sidebar:
    st.header("Beállítások")
    uploaded = st.file_uploader("Symptom2Disease.csv", type="csv")
    emb_dim = st.slider("Embedding méret", 16, 128, 64, step=16)
    gru_units = st.slider("GRU egységek", 16, 128, 64, step=16)
    epochs = st.slider("Max epochok", 10, 100, 40, step=5)

source = uploaded if uploaded is not None else "Symptom2Disease.csv"
try:
    df = load_data(source)
except FileNotFoundError:
    st.info("Töltsd fel a Symptom2Disease.csv fájlt, vagy tedd az app.py mellé.")
    st.stop()

with st.expander(f"Adatok ({len(df)} egyedi sor, {df['label'].nunique()} betegség)"):
    st.dataframe(df.head(20), use_container_width=True)
    st.bar_chart(df["label"].value_counts())

if st.button("Modell tanítása", type="primary") or "trained" in st.session_state:
    st.session_state["trained"] = True
    model, encoder, hist, test_acc = train_model(df, emb_dim, gru_units, epochs)

    st.metric("Teszt pontosság", f"{test_acc:.1%}")
    st.line_chart(
        pd.DataFrame(
            {
                "train acc": hist["accuracy"],
                "val acc": hist["val_accuracy"],
            }
        )
    )

    st.subheader("Próbáld ki")
    text = st.text_area(
        "Írd le a tüneteket angolul:",
        "I have a red, itchy rash with dry scaly patches on my elbows and knees.",
    )
    if st.button("Előrejelzés") and text.strip():
        probs = model.predict(tf.constant([[text]]), verbose=0)[0]
        top = np.argsort(probs)[::-1][:3]
        for i in top:
            st.write(f"**{encoder.classes_[i]}** – {probs[i]:.1%}")
            st.progress(float(probs[i]))
else:
    st.info("Állítsd be a paramétereket, majd kattints a **Modell tanítása** gombra.")
