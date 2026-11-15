# %%
import os
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
import re, io, json, time, copy, hashlib, zipfile, platform
from pathlib import Path
from urllib.request import urlopen
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sklearn
from threadpoolctl import threadpool_limits
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             log_loss, confusion_matrix, classification_report,
                             ConfusionMatrixDisplay)
threadpool_limits(limits=1)
SEED = 42
np.random.seed(SEED)
OUTPUT = Path('resultados')
OUTPUT.mkdir(exist_ok=True)
print('Python:', platform.python_version())
print('scikit-learn:', sklearn.__version__)
print('NumPy:', np.__version__, '| pandas:', pd.__version__)


# %%
DATA_URL = 'https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip'
local_zip = Path('data/sms.zip')
if local_zip.exists():
    archive_bytes = local_zip.read_bytes()
else:
    with urlopen(DATA_URL, timeout=60) as response:
        archive_bytes = response.read()
with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
    raw_bytes = archive.read('SMSSpamCollection')
DATA_SHA256 = hashlib.sha256(raw_bytes).hexdigest()
assert DATA_SHA256 == '7d039a24a6083ed9ef0f806ebad56bbb976e3aeb8de05669173bfdc4996c239d', 'Fonte mudou. Revise os dados antes de comparar com os resultados registrados.'
rows = [line.split('\t', 1) for line in raw_bytes.decode('utf-8-sig').splitlines() if line.strip()]
assert all(len(row) == 2 for row in rows), 'Linha sem rótulo e texto.'
raw = pd.DataFrame(rows, columns=['label', 'text'])
print('Registros lidos:', len(raw))
print('SHA-256 do texto original:', DATA_SHA256)
print(raw['label'].value_counts().to_string())


# %%
def clean_text(text):
    return re.sub(r'\s+', ' ', str(text).lower()).strip()

valid = raw.dropna(subset=['label', 'text']).copy()
valid = valid[valid['label'].isin(['ham', 'spam'])].copy()
valid['clean'] = valid['text'].map(clean_text)
valid = valid[valid['clean'].str.len() > 0].copy()
conflicts = valid.groupby('clean')['label'].nunique()
conflicting_texts = set(conflicts[conflicts > 1].index)
no_conflict = valid[~valid['clean'].isin(conflicting_texts)]
data = no_conflict.drop_duplicates('clean').reset_index(drop=True)
data['target'] = data['label'].map({'ham': 0, 'spam': 1})
train, remaining = train_test_split(data, test_size=0.30, stratify=data['target'], random_state=SEED)
val, test = train_test_split(remaining, test_size=0.50, stratify=remaining['target'], random_state=SEED)
assert set(train.clean).isdisjoint(val.clean)
assert set(train.clean).isdisjoint(test.clean)
assert set(val.clean).isdisjoint(test.clean)
split_summary = pd.DataFrame({
    name: {'normal': int((part.target == 0).sum()), 'spam': int(part.target.sum()), 'total': len(part)}
    for name, part in [('treino', train), ('validacao', val), ('teste', test)]
}).T
print('Grupos conflitantes removidos:', len(conflicting_texts))
print('Duplicatas removidas:', len(no_conflict) - len(data))
print('Total após limpeza:', len(data))
print(split_summary.to_string())
print('Distribuição final (%):')
print((data.label.value_counts(normalize=True) * 100).round(2).to_string())
split_summary.to_csv(OUTPUT / 'divisao_dados.csv')


# %%
vectorizer = TfidfVectorizer(max_features=3000, min_df=2, lowercase=False, norm='l2')
X_train = vectorizer.fit_transform(train['clean'])
X_val = vectorizer.transform(val['clean'])
X_test = vectorizer.transform(test['clean'])
y_train, y_val, y_test = train.target.to_numpy(), val.target.to_numpy(), test.target.to_numpy()
print('Forma do treino (mensagens, palavras):', X_train.shape)
sample_vector = vectorizer.transform([clean_text('Free prize call now')])
words = vectorizer.get_feature_names_out()
print('Exemplo numérico:', {words[j]: round(float(sample_vector[0,j]), 3) for j in sample_vector.indices})


# %%
majority = DummyClassifier(strategy='most_frequent').fit(X_train, y_train)
start = time.perf_counter()
baseline = LogisticRegression(C=1.0, max_iter=1000, random_state=SEED)
baseline.fit(X_train, y_train)
baseline_seconds = time.perf_counter() - start
print('Baselines treinadas. Tempo da regressão logística:', round(baseline_seconds, 3), 's')


# %%
model = MLPClassifier(hidden_layer_sizes=(16,), activation='relu', solver='adam',
                      alpha=0.001, batch_size=32, learning_rate_init=0.001,
                      random_state=SEED, shuffle=True)
history = []
best_loss, stale, best_epoch = float('inf'), 0, 0
start = time.perf_counter()
for epoch in range(1, 41):
    model.partial_fit(X_train, y_train, classes=np.array([0, 1]))
    train_prob = model.predict_proba(X_train)[:, 1]
    val_prob = model.predict_proba(X_val)[:, 1]
    val_loss = log_loss(y_val, val_prob, labels=[0, 1])
    history.append({'epoch': epoch,
                    'train_loss': log_loss(y_train, train_prob, labels=[0, 1]),
                    'val_loss': val_loss,
                    'train_accuracy': accuracy_score(y_train, train_prob >= 0.5),
                    'val_accuracy': accuracy_score(y_val, val_prob >= 0.5)})
    if val_loss < best_loss - 0.0001:
        best_loss, stale, best_epoch = val_loss, 0, epoch
        best_model = copy.deepcopy(model)
    else:
        stale += 1
    if stale >= 6:
        break
training_seconds = time.perf_counter() - start
model = best_model
history = pd.DataFrame(history)
history.to_csv(OUTPUT / 'historico.csv', index=False)
print('Épocas executadas:', len(history), '| época selecionada:', best_epoch)
print('Tempo de treino e acompanhamento:', round(training_seconds, 3), 's')
print('Ativação de saída:', model.out_activation_)
print('Parâmetros:', sum(w.size for w in model.coefs_) + sum(b.size for b in model.intercepts_))
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for name, label in [('train', 'Treino'), ('val', 'Validação')]:
    axes[0].plot(history.epoch, history[name + '_loss'], label=label)
    axes[1].plot(history.epoch, history[name + '_accuracy'], label=label)
for ax in axes:
    ax.axvline(best_epoch, color='gray', linestyle='--', label='Época selecionada')
    ax.set_xlabel('Época'); ax.legend(); ax.grid(alpha=0.2)
axes[0].set_title('Entropia cruzada (sem termo L2)')
axes[1].set_title('Acurácia')
fig.tight_layout()
fig.savefig(OUTPUT / 'treinamento.png', dpi=160)
plt.show()


# %%
THRESHOLD = 0.5
models = {'Classe majoritária': majority, 'Regressão logística': baseline, 'Rede neural MLP': model}
metrics = []
predictions = {}
for name, fitted in models.items():
    prob = fitted.predict_proba(X_test)[:, 1]
    pred = (prob >= THRESHOLD).astype(int)
    predictions[name] = (prob, pred)
    metrics.append({'Modelo': name, 'Acurácia': accuracy_score(y_test, pred),
                    'Precisão spam': precision_score(y_test, pred, zero_division=0),
                    'Recall spam': recall_score(y_test, pred, zero_division=0),
                    'F1 spam': f1_score(y_test, pred, zero_division=0)})
results = pd.DataFrame(metrics)
print(results.round(4).to_string(index=False))
results.to_csv(OUTPUT / 'metricas.csv', index=False)
test_prob, test_pred = predictions['Rede neural MLP']
cm = confusion_matrix(y_test, test_pred, labels=[0, 1])
print('Relatório da rede:')
print(classification_report(y_test, test_pred, target_names=['normal', 'spam'], zero_division=0))
fig, ax = plt.subplots(figsize=(5, 4))
ConfusionMatrixDisplay(cm, display_labels=['normal', 'spam']).plot(ax=ax, colorbar=False, cmap='Blues')
ax.set_title('Rede neural: teste reservado')
fig.tight_layout(); fig.savefig(OUTPUT / 'matriz_confusao.png', dpi=160); plt.show()
delta = float(results.iloc[2]['F1 spam'] - results.iloc[1]['F1 spam'])
print('Diferença de F1 (rede menos regressão logística):', round(delta, 4))
print('Escolha experimental:', 'rede neural' if delta > 0 else 'regressão logística')
print('A decisão real também depende de latência, custos e validação em dados atuais.')


# %%
def redact(text):
    text = re.sub(r'https?://\S+|www\.\S+|[\w.-]+@[\w.-]+', '[CONTATO]', text)
    return re.sub(r'\d[\d\s()+.-]{4,}\d', '[NÚMERO]', text)

test_view = test[['text', 'target']].reset_index(drop=True).copy()
test_view['prediction'] = test_pred
test_view['spam_score'] = test_prob
test_view['correct'] = test_view.target == test_view.prediction
examples = []
for correct in [True, False]:
    candidates = test_view[test_view.correct == correct]
    if len(candidates):
        row = candidates.iloc[0]
        example = {'tipo': 'Acerto' if correct else 'Erro', 'texto': redact(row.text),
                   'esperado': 'spam' if row.target else 'normal',
                   'previsto': 'spam' if row.prediction else 'normal',
                   'escore_spam': float(row.spam_score)}
        examples.append(example)
        print(json.dumps(example, ensure_ascii=False, indent=2))
print('Hipótese para erros: texto ambíguo, vocabulário raro ou perda da ordem das palavras.')
(OUTPUT / 'exemplos.json').write_text(json.dumps(examples, ensure_ascii=False, indent=2), encoding='utf-8')


# %%
def classificar(message):
    if not isinstance(message, str) or not message.strip():
        return {'aviso': 'Digite uma mensagem em inglês.'}
    vector = vectorizer.transform([clean_text(message)])
    if vector.nnz == 0:
        return {'aviso': 'Nenhuma palavra conhecida. Não há base para classificar.'}
    score = float(model.predict_proba(vector)[0, 1])
    return {'classe': 'spam' if score >= THRESHOLD else 'normal',
            'escore_spam': round(score, 4), 'limiar': THRESHOLD}

print(classificar('Can we meet for lunch tomorrow?'))
print(classificar('Congratulations! You won a free prize. Call now to claim your reward!'))
assert 'aviso' in classificar('')
assert 'aviso' in classificar('zzzzqxxyy')
try:
    import ipywidgets as widgets
    from IPython.display import display, clear_output
    field = widgets.Textarea(value='Can we meet for lunch tomorrow?', description='SMS:')
    button = widgets.Button(description='Classificar')
    output_widget = widgets.Output()
    def on_click(_):
        with output_widget:
            clear_output(wait=True)
            print(classificar(field.value))
    button.on_click(on_click)
    display(field, button, output_widget)
except ImportError:
    print('Campo interativo indisponível. Use classificar("sua mensagem em inglês").')


# %%
summary = {
    'data_sha256': DATA_SHA256, 'raw_count': len(raw), 'clean_count': len(data),
    'duplicate_count': len(no_conflict) - len(data), 'conflict_groups': len(conflicting_texts),
    'split': split_summary.to_dict(orient='index'), 'features': X_train.shape[1],
    'epochs_run': len(history), 'best_epoch': best_epoch,
    'training_seconds': training_seconds, 'baseline_seconds': baseline_seconds,
    'parameters': sum(w.size for w in model.coefs_) + sum(b.size for b in model.intercepts_),
    'confusion_matrix': cm.tolist(), 'metrics': metrics, 'delta_f1': delta,
    'environment': {'python': platform.python_version(), 'sklearn': sklearn.__version__,
                    'numpy': np.__version__, 'pandas': pd.__version__},
    'seed': SEED, 'threshold': THRESHOLD,
}
(OUTPUT / 'resumo.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
print('Resultados salvos em:', OUTPUT.resolve())
