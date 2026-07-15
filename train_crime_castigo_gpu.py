#!/usr/bin/env python3
"""
Crime e Castigo - RNN Text Generation with GPU Support
Otimizado para CUDA no Ubuntu
"""

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # Reduz verbosidade do TF

import numpy as np
import requests
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Embedding, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
import pickle

print("=" * 60)
print("🚀 Crime e Castigo - RNN Text Generation with CUDA")
print("=" * 60)

# Verificar GPU
print("\n📊 GPU Status:")
print(f"  - GPUs disponíveis: {len(tf.config.list_physical_devices('GPU'))}")
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    for gpu in gpus:
        print(f"    ✓ {gpu}")
else:
    print("    ⚠ Nenhuma GPU detectada - usando CPU")

# ==================== CONFIGURAÇÃO ====================
LIVRO_ID = 2554  # Crime and Punishment, Fyodor Dostoyevsky
EMBEDDING_DIM = 96
RNN_UNITS = 256
COMPRIMENTO_SEQ = 50
EPOCHS = 3
BATCH_SIZE = 32
CHARS_TREINO = 300000
TAMANHO_SAIDA = 200
TEMPERATURE = 0.7

print(f"\n⚙️ Configuração:")
print(f"  - Livro ID: {LIVRO_ID}")
print(f"  - Caracteres de treino: {CHARS_TREINO}")
print(f"  - Épocas: {EPOCHS}")
print(f"  - Batch size: {BATCH_SIZE}")

# ==================== DOWNLOAD ====================
print(f"\n📥 Baixando Crime e Castigo...")
url = f'https://www.gutenberg.org/cache/epub/{LIVRO_ID}/pg{LIVRO_ID}.txt'

try:
    response = requests.get(url, timeout=10)
    response.raise_for_status()
    texto_livro = response.text
    marcador_inicio = "*** START OF THE PROJECT GUTENBERG EBOOK"
    pos_inicio = texto_livro.find(marcador_inicio)
    if pos_inicio != -1:
        texto_livro = texto_livro[texto_livro.find("\n", pos_inicio) + 1:]
    print(f"  ✓ Livro baixado! {len(texto_livro):,} caracteres")
except requests.RequestException:
    print("  ⚠ Erro ao baixar - usando dados de exemplo")
    texto_livro = "Crime e castigo é um romance russo de Fiódor Dostoiévski. " * 100

# ==================== PROCESSAMENTO ====================
print(f"\n🔄 Processando dados...")

# Mapear caracteres
caracteres_unicos = sorted(set(texto_livro[:CHARS_TREINO]))
char_para_idx = {c: i for i, c in enumerate(caracteres_unicos)}
idx_para_char = {i: c for c, i in char_para_idx.items()}

print(f"  - Caracteres únicos: {len(caracteres_unicos)}")

# Criar sequências
X_train = []
y_train = []

for i in range(0, len(texto_livro[:CHARS_TREINO]) - COMPRIMENTO_SEQ - 1, 1):
    seq_input = texto_livro[i:i+COMPRIMENTO_SEQ]
    char_output = texto_livro[i+COMPRIMENTO_SEQ]
    
    X_train.append([char_para_idx.get(c, 0) for c in seq_input])
    y_train.append(char_para_idx.get(char_output, 0))

X_train = np.array(X_train)
y_train = np.array(y_train)

print(f"  - X_train shape: {X_train.shape}")
print(f"  - y_train shape: {y_train.shape}")

# ==================== MODELO ====================
print(f"\n🧠 Construindo modelo RNN...")

modelo = Sequential([
    Embedding(len(caracteres_unicos), EMBEDDING_DIM),
    LSTM(RNN_UNITS, return_sequences=True),
    Dropout(0.2),
    LSTM(RNN_UNITS),
    Dropout(0.2),
    Dense(len(caracteres_unicos), activation='softmax')
])

modelo.compile(
    optimizer=Adam(learning_rate=0.001),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

print("  ✓ Modelo compilado!")

# ==================== TREINAMENTO ====================
print(f"\n⏳ Iniciando treinamento com GPU...")
print(f"  Épocas: {EPOCHS}, Batch size: {BATCH_SIZE}")
print("-" * 60)

historico = modelo.fit(
    X_train, 
    y_train,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    validation_split=0.2,
    callbacks=[
        EarlyStopping(
            monitor='val_loss',
            patience=1,
            restore_best_weights=True
        ),
        ModelCheckpoint(
            'melhor_modelo_crime_castigo.keras',
            monitor='val_loss',
            save_best_only=True
        )
    ],
    verbose=2
)

print("-" * 60)
print(f"\n✓ Treinamento concluído!")
print(f"  - Loss final: {historico.history['loss'][-1]:.4f}")
print(f"  - Validation Loss: {historico.history['val_loss'][-1]:.4f}")
print(f"  - Accuracy final: {historico.history['accuracy'][-1]:.4f}")

# ==================== SALVAR MODELO ====================
print(f"\n💾 Salvando modelo...")
modelo.save('modelo_crime_castigo.keras')
print("  ✓ Modelo salvo: modelo_crime_castigo.keras")

# Salvar mapeamento de caracteres
with open('char_mapping.pkl', 'wb') as f:
    pickle.dump((char_para_idx, idx_para_char, caracteres_unicos), f)
print("  ✓ Mapeamento salvo: char_mapping.pkl")

# ==================== GERAÇÃO ====================
print(f"\n🎨 Gerando texto...")

def gerar_texto(seed_text, tamanho_saida=TAMANHO_SAIDA, temperature=TEMPERATURE):
    texto_gerado = seed_text
    
    for _ in range(tamanho_saida):
        seq = seed_text[-COMPRIMENTO_SEQ:] if len(seed_text) >= COMPRIMENTO_SEQ else seed_text
        seq_indices = np.array([[char_para_idx.get(c, 0) for c in seq]])
        
        predicao = modelo.predict(seq_indices, verbose=0)
        
        # Aplicar temperature
        predicao = predicao[-1, :] ** (1.0 / temperature)
        predicao = predicao / np.sum(predicao)
        
        # Escolher com probabilidade
        proximo_char_idx = np.random.choice(range(len(caracteres_unicos)), p=predicao)
        proximo_char = caracteres_unicos[proximo_char_idx] if proximo_char_idx < len(caracteres_unicos) else ' '
        
        texto_gerado += proximo_char
        seed_text += proximo_char
    
    return texto_gerado

# Testar diferentes seeds
seeds = ["Raskolnikov", "The man", "His conscience", "The crime"]

for seed in seeds:
    print(f"\n{'='*60}")
    print(f"Seed: '{seed}'")
    print(f"{'='*60}")
    texto = gerar_texto(seed, tamanho_saida=TAMANHO_SAIDA, temperature=0.7)
    print(texto)

print("\n" + "=" * 60)
print("✨ Concluído!")
print("=" * 60)
