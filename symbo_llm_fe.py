"""
SymboLLM-FE: Symbolic Classification + LLM Feature Engineering
===========================================================
Minimal reproducible pipeline for academic dataset (3-class classification).

Pipeline:
  1. Load & preprocess  →  label-encode target, rename to X0..Xn
  2. SHAP-based sorting →  CatBoostClassifier SHAP on training set only
  3. SR sliding window   →  gplearn SymbolicClassifier (One-vs-Rest, binary)
  4. Output formulas     →  save (rule, Accuracy) to results.csv
  5. LLM prompt build    →  construct prompt, call LLM API
  6. Parse & execute     →  extract code blocks, apply feature engineering
  7. Downstream eval     →  CatBoostClassifier with 3-seed cross-validation

Dependencies: numpy, pandas, scikit-learn, gplearn, catboost, shap, openai
"""

import csv
import re
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score,
                               mean_absolute_error)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from gplearn.genetic import SymbolicClassifier
from catboost import CatBoostClassifier
import shap

# ============================================================================
# 1. Load & preprocess dataset
# ============================================================================
print("=" * 60)
print("[Step 1] Loading and preprocessing dataset...")
print("=" * 60)

df = pd.read_csv("academic.csv")
df = df.fillna(0)

target_col = df.columns[-1]
le = LabelEncoder()
df[target_col] = le.fit_transform(df[target_col])
print(f"  Target classes: {dict(zip(le.classes_.tolist(), range(len(le.classes_))))}")

df.iloc[:, :-1] = df.iloc[:, :-1].astype('float32')
df[target_col] = df[target_col].astype('int64')
n_features = len(df.columns) - 1
df.columns = [f'X{i}' for i in range(len(df.columns))]
target_col = df.columns[-1]

print(f"  Input shape: {df.shape}  ({n_features} features + 1 target)")
print(f"  Target column: {target_col}")

# [Fixed split] One-shot train / val / test split used throughout the pipeline.
y_all = df[target_col].values
all_idx = np.arange(len(df))
train_idx, test_idx = train_test_split(
    all_idx, test_size=0.2, random_state=42, stratify=y_all
)
train_idx, val_idx = train_test_split(
    train_idx, test_size=0.25, random_state=42, stratify=y_all[train_idx]
)
print(f"  Fixed split: train={len(train_idx)}  val={len(val_idx)}  test={len(test_idx)}")

# ============================================================================
# 2. SHAP-based feature importance sorting (no data leakage)
# ============================================================================
print("\n" + "=" * 60)
print("[Step 2] Computing SHAP-based feature importance...")
print("=" * 60)

X_shap = df.iloc[train_idx, :-1]
y_shap = df.iloc[train_idx, -1]

shap_model = CatBoostClassifier(
    iterations=1000, learning_rate=0.03, depth=6,
    logging_level='Silent', random_seed=42,
    loss_function='MultiClass'
)
shap_model.fit(X_shap, y_shap)

explainer = shap.TreeExplainer(shap_model)
shap_values = explainer.shap_values(X_shap)

if isinstance(shap_values, list):
    feature_importance = np.mean(np.abs(shap_values), axis=(0, 1))
else:
    feature_importance = np.abs(shap_values).mean(axis=0)

importance_df = pd.DataFrame({
    'Feature': df.columns[:-1],
    'SHAP_Value': feature_importance
}).sort_values(by='SHAP_Value', ascending=True)

print("  Feature importance (SHAP on training set, ascending):")
for _, row in importance_df.iterrows():
    print(f"    {row['Feature']:>5s}: {row['SHAP_Value']:.6f}")

sorted_cols = importance_df['Feature'].tolist() + [target_col]
df = df[sorted_cols]
print(f"  Columns reordered by SHAP importance (computed on training set only).")

# ============================================================================
# 3. Symbolic Classification: sliding window over SHAP-sorted columns
#    gplearn.SymbolicClassifier is BINARY-ONLY → use One-vs-Rest (3 binary SRs).
#    (If runtime is a concern, switch to single binary task y==1 vs rest.)
# ============================================================================
print("\n" + "=" * 60)
print("[Step 3] Running Symbolic Classification (sliding window, OvR)...")
print("=" * 60)

X_train = df.iloc[train_idx, :-1]
y_train = df.iloc[train_idx, -1]
X_val   = df.iloc[val_idx,   :-1]
y_val   = df.iloc[val_idx,   -1]
X_test  = df.iloc[test_idx,  :-1]
y_test  = df.iloc[test_idx,  -1]

l = len(X_train.columns)
df_new = df.iloc[:, :-1].copy()
count = l
sr_count = 0

with open('results.csv', 'w', newline='') as f:
    csv.writer(f).writerow(['Formula', 'Accuracy'])

n_classes = len(np.unique(y_train))
print(f"  Total features: {l}")
print(f"  Window range: [{l // 2}, {2 * (l // 2) - 1}]")
print(f"  Number of SR fits: {(l // 2) * ((l // 2) + 3) // 2 * n_classes} "
      f"(OvR × {n_classes} classes)")
print(f"  Fitting (this may take a while)...")

for i in range(0, l // 2):
    for j in range(0, l // 2 - i + 1):
        w = l // 2 + i
        X_train_sub = X_train.iloc[:, j:j + w].fillna(0)
        X_val_sub   = X_val.iloc[:,   j:j + w].fillna(0)
        X_test_sub  = X_test.iloc[:,  j:j + w].fillna(0)

        for c in range(n_classes):
            y_bin_tr  = (y_train == c).astype(int).values
            y_bin_val = (y_val == c).astype(int).values

            est_gp_c = SymbolicClassifier(
                population_size=20000,
                generations=120,
                stopping_criteria=0.0001,
                tournament_size=100,
                p_crossover=0.9,
                function_set=('add', 'sub', 'mul', 'div', 'sqrt', 'log',
                              'abs', 'neg', 'inv', 'max', 'min',
                              'sin', 'cos', 'tan'),
                random_state=42,
                verbose=0
            )
            est_gp_c.fit(X_train_sub, y_bin_tr)

            y_pred_val_c = np.nan_to_num(est_gp_c.predict(X_val_sub)).astype(int)
            acc_c = accuracy_score(y_bin_val, y_pred_val_c)

            rule = str(est_gp_c._program)
            sr_count += 1
            if sr_count % 10 == 0:
                print(f"    [{sr_count}] Val Acc(class {c})={acc_c:.4f}  |  {rule[:80]}...")

            with open('results.csv', 'a', newline='') as f:
                csv.writer(f).writerow([f"[class {c}] {rule}", acc_c])

            new_feature_name = f'X{count}'
            try:
                p_train = est_gp_c.predict_proba(X_train_sub)[:, 1]
                p_val   = est_gp_c.predict_proba(X_val_sub)[:, 1]
                p_test  = est_gp_c.predict_proba(X_test_sub)[:, 1]
            except (IndexError, AttributeError):
                p_train = est_gp_c.predict(X_train_sub).astype('float32')
                p_val   = est_gp_c.predict(X_val_sub).astype('float32')
                p_test  = est_gp_c.predict(X_test_sub).astype('float32')

            df_new.loc[train_idx, new_feature_name] = p_train
            df_new.loc[val_idx,   new_feature_name] = p_val
            df_new.loc[test_idx,  new_feature_name] = p_test
            count += 1

print(f"  SR complete: {sr_count} formulas generated.")
print(f"  New features added: {count - l} columns")
print(f"  Output saved to: results.csv")

# ============================================================================
# 4. Build LLM prompt
# ============================================================================
print("\n" + "=" * 60)
print("[Step 4] Building LLM prompt...")
print("=" * 60)

rules_df = pd.read_csv('results.csv')
TOP_K = min(30, len(rules_df))
top_rules = rules_df.nlargest(TOP_K, 'Accuracy')

formula_table_lines = []
for _, row in top_rules.iterrows():
    formula_table_lines.append(f"| {row['Formula']} | {row['Accuracy']:.4f} |")
formula_table = "\n".join(formula_table_lines)

feature_cols = [f"X{i}" for i in range(n_features)]

LLM_PROMPT = (
    "# Task Description\n\n"
    "You are an expert data scientist tasked with improving a downstream "
    "3-class classification model by generating new features and dropping "
    f"redundant ones. The target variable is `{target_col}` "
    "(encoded as 0=Dropout, 1=Graduate, 2=Enrolled).\n\n"
    "# Dataset Information\n\n"
    f"- The raw dataset has {n_features} columns named from `X0` to "
    f"`X{n_features - 1}`.\n"
    "- The downstream task is multi-class classification, and the evaluation "
    "metric is Accuracy.\n\n"
    "# Prior Knowledge from Symbolic Classifier\n\n"
    "The following table presents symbolic rules derived from the dataset. "
    "Each rule shows how the target variable can be approximated by combining "
    "selected feature subsets. The Accuracy indicates the classification "
    "performance of the Symbolic Classifier model on the validation set using "
    "the corresponding formula.\n\n"
    "| Formula | Accuracy |\n"
    "|---------|----------|\n"
    f"{formula_table}\n\n"
    "# Instructions\n\n"
    "Please consider these formulas and their performance comprehensively. "
    "Make full use of your prior knowledge to propose new features that can "
    "further improve the model's performance. Note that:\n\n"
    "- New features can be directly derived from the formulas below, but you "
    "should **not** simply convert all formulas.\n"
    "- Instead, you must analyze all formulas holistically and examine the "
    "relationships between the features.\n\n"
    "# Code Requirements\n\n"
    "You will write Python code to generate additional columns and optionally "
    "drop redundant columns. The code will be evaluated on a holdout set using "
    "Accuracy.\n\n"
    "## Naming Convention\n\n"
    "- New column names must follow the existing naming scheme.\n"
    f"- If the last existing column is `X{n_features - 1}`, the first new "
    f"column should be named `X{n_features}`, then `X{n_features + 1}`, and so "
    "on.\n\n"
    "## Format for Adding Columns\n\n"
    "Each added column must include a comment block with feature name, reason, "
    "and usefulness.\n\n"
    "```python\n"
    "# Feature name: <descriptive_name>\n"
    "# Reason: <why this feature is proposed>\n"
    "# Usefulness: <how it helps predict the target according to given rules>\n"
    "df['X{next_index}'] = ...  # computation using existing columns\n"
    "```\n\n"
    "## Format for Dropping Columns\n\n"
    "Each dropped column must include an explanation.\n\n"
    "```python\n"
    "# Explanation: <why this column is redundant or harmful>\n"
    "df.drop(columns=['X{col_index}'], inplace=True)\n"
    "```\n\n"
    "## Code Block Rules\n\n"
    "- Each code block starts with ```python and ends with ```.\n"
    "- Added columns can be used in subsequent code blocks.\n"
    "- Dropped columns are no longer available.\n\n"
    "# Output\n\n"
    "Generate one or more code blocks following the above format."
)

print(f"  Prompt built: {len(LLM_PROMPT)} characters, {TOP_K} formulas included.")

with open('llm_prompt.txt', 'w', encoding='utf-8') as f:
    f.write(LLM_PROMPT)
print(f"  Prompt saved to: llm_prompt.txt")

# ============================================================================
# 5. LLM API call — generate feature engineering code
# ============================================================================
print("\n" + "=" * 60)
print("[Step 5] Calling LLM API to generate feature code...")
print("=" * 60)

from openai import OpenAI
import re

client = OpenAI(
    api_key="YOUR_API_KEY",
    base_url="YOUR_ENDPOINT",
)

completion = client.chat.completions.create(
    model="YOUR_MODEL",
    messages=[{"role": "user", "content": LLM_PROMPT}],
)

raw_response = completion.choices[0].message.content
print(f"  LLM response received: {len(raw_response)} characters.")

# ============================================================================
# 6. Parse LLM output and execute feature engineering
# ============================================================================
print("\n" + "=" * 60)
print("[Step 6] Parsing and executing LLM-generated code...")
print("=" * 60)

code_blocks = re.findall(r'```python\s*\n(.*?)```', raw_response, re.DOTALL)
if not code_blocks:
    code_blocks = re.findall(r'```\s*\n(.*?)```', raw_response, re.DOTALL)

print(f"  Found {len(code_blocks)} code block(s).")

# FIX: start from df_new (contains SR-generated features), not df.
y = df[target_col]
df_feat = df_new.copy()

for idx, block in enumerate(code_blocks):
    cleaned = block.strip()
    cleaned = cleaned.replace('```end', '').replace('```', '')

    print(f"\n  --- Code block {idx + 1} ---")
    for line in cleaned.split('\n')[:5]:
        print(f"    {line}")
    if len(cleaned.split('\n')) > 5:
        print(f"    ... ({len(cleaned.split(chr(10)))} lines total)")

    local_vars = {'df': df_feat, 'pd': pd, 'np': np, 'math': __import__('math')}
    exec(cleaned, {'__builtins__': __builtins__}, local_vars)
    df_feat = local_vars['df']

print(f"\n  Feature engineering complete.")
print(f"  Features after LLM: {df_feat.shape[1]} columns (was {n_features})")

with open('features_after_llm.csv', 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(list(df_feat.columns))
    for _, row in df_feat.iterrows():
        writer.writerow(row.tolist())
print(f"  Augmented features saved to: features_after_llm.csv")

# ============================================================================
# 7. Downstream CatBoost evaluation (classification)
# ============================================================================
print("\n" + "=" * 60)
print("[Step 7] Evaluating downstream CatBoost classifier...")
print("=" * 60)

X = df_feat.replace([np.inf, -np.inf], np.nan).fillna(0)
y = df[target_col]

X_tr = X.iloc[train_idx]
y_tr = y.iloc[train_idx]
X_te = X.iloc[test_idx]
y_te = y.iloc[test_idx]

results = {'Accuracy': [], 'F1': [], 'AUC': []}

for seed in [42, 3407, 264738]:
    model = CatBoostClassifier(
        iterations=1000, learning_rate=0.03, depth=6,
        logging_level='Silent', random_seed=seed,
        loss_function='MultiClass'
    )
    model.fit(X_tr, y_tr)
    y_pred = model.predict(X_te)
    y_proba = model.predict_proba(X_te)

    acc = accuracy_score(y_te, y_pred)
    f1 = f1_score(y_te, y_pred, average='macro')
    auc = roc_auc_score(y_te, y_proba, multi_class='ovr', average='macro')

    results['Accuracy'].append(acc)
    results['F1'].append(f1)
    results['AUC'].append(auc)

    print(f"  Seed {seed}: Acc={acc:.4f}  F1={f1:.4f}  AUC={auc:.4f}")

print(f"\n  {'Metric':<10} {'Mean ± Std':<20}")
print(f"  {'-'*10} {'-'*20}")
for metric in ['Accuracy', 'F1', 'AUC']:
    mean_val = np.mean(results[metric])
    std_val = np.std(results[metric])
    print(f"  {metric:<10} {mean_val:.4f} ± {std_val:.4f}")

print("\n" + "=" * 60)
print("[Pipeline complete]")
print("=" * 60)
