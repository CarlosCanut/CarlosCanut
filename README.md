
## Baseline analysis · VALIDATION

### 1. How many ID1 predictions match the reference?

Compare the selected model with always guessing the most common TRAIN ID. **Accuracy** counts every call equally. **Macro F1** gives each ID present in VALIDATION equal weight. **Weighted F1** gives frequent IDs more weight. If labels came from Claude, these scores measure agreement with Claude.

We use the selected model once. All following cells reuse these predictions. Only aggregate counts and IDs are shown.


```
from IPython.display import display
import matplotlib.pyplot as plt

calls = validation[[TARGET, 'group_id']].rename(columns={TARGET: 'Actual'}).copy()
with threadpool_limits(limits=2):
    calls['Predicted'] = best_model.predict(validation[TEXT])

errors = calls[calls.Actual != calls.Predicted]
n = len(calls)
accuracy = 100 * (n - len(errors)) / n

summary = []
for name, pred in [('Most common ID', np.full(n, majority_id)), ('Selected model', calls.Predicted)]:
    m = evaluate(calls.Actual, pred, trained_classes)
    correct = (calls.Actual == pred).sum()
    summary.append([name, correct, n - correct, 100*m['accuracy'],
                    100*m['macro_f1_observed_classes'], 100*m['weighted_f1']])

print(f'Validation calls: {n}  |  Errors: {len(errors)}  |  One correction adds {100/n:.2f} percentage points')
display(pd.DataFrame(summary, columns=['Method', 'Correct', 'Errors', 'Accuracy %',
                                       'Macro F1 %', 'Weighted F1 %']).set_index('Method').round(2))
```

### 2. Which IDs have the most training data?

The bars show each ID’s share of its own split, so TRAIN and VALIDATION are comparable despite different sizes. Start with the ten largest TRAIN classes. The numbers beside each bar count calls. A missing orange bar means that ID has no validation examples.

**Read with care** · An ID with no validation examples has no measurable recall here. Use `support` to see counts for every ID.

```
support = pd.DataFrame({'Train': train[TARGET].value_counts(),
                        'Validation': calls.Actual.value_counts()}).fillna(0).astype(int)
support = support.sort_values('Train', ascending=False)
support.index.name = 'ID1'
print(f'{len(support)} trained IDs  |  {(support.Validation == 0).sum()} absent from validation')

shares = 100 * support / support.sum()
ax = shares.head(10).plot.barh(figsize=(8, 4), color=['#23648B', '#D16632'], width=0.76)
for bars, column in zip(ax.containers, support.columns):
    ax.bar_label(bars, labels=support[column].head(10).tolist(), padding=3, fontsize=8)
ax.margins(x=0.15)
ax.invert_yaxis()
ax.set(xlabel='Share of calls in each split (%)', ylabel='ID1')
ax.legend(frameon=False, bbox_to_anchor=(1, 1))
plt.tight_layout()
plt.show()
```

### 3. Which IDs are missed or predicted too often?

**Missed** counts calls with this reference ID that went elsewhere. **False alarms** counts other calls incorrectly assigned to this ID. **Recall** is the percentage of actual calls found. **Precision** is the percentage of predictions that were correct.

The table includes the five IDs with the most misses and the five with the most false alarms. An ID can appear in both lists. Check the counts before drawing conclusions from a high percentage. A dash means the rate has no denominator.

```
by_id = support.copy()
by_id['Predicted'] = calls.Predicted.value_counts().reindex(by_id.index, fill_value=0)
by_id['Missed'] = errors.Actual.value_counts().reindex(by_id.index, fill_value=0)
correct = by_id.Validation - by_id.Missed
by_id['False alarms'] = by_id.Predicted - correct
by_id['Recall %'] = 100 * correct / by_id.Validation
by_id['Precision %'] = 100 * correct / by_id.Predicted
by_id['F1 %'] = 200 * correct / (by_id.Validation + by_id.Predicted)

focus = pd.concat([by_id.nlargest(5, 'Missed'), by_id.nlargest(5, 'False alarms')])
focus = focus[~focus.index.duplicated()].sort_values(['Missed', 'False alarms'], ascending=False)
display(focus.round(1).fillna('—'))
```

#### Do IDs with fewer examples account for most mistakes?

Each row groups IDs by their **number of TRAIN calls**. Compare **Accuracy %** with **Errors**. A small group can have the lowest accuracy but contribute few mistakes overall. An ID absent from validation contributes to the ID count only.

```
bands = pd.cut(by_id.Train, bins=[0, 5, 10, 20, 50, 100, np.inf],
               labels=['1–5', '6–10', '11–20', '21–50', '51–100', '101+'])
volume = by_id.groupby(bands, observed=True).agg(
    IDs=('Train', 'size'), Calls=('Validation', 'sum'), Errors=('Missed', 'sum'))
volume.index.name = 'Train calls per ID'
volume['Accuracy %'] = 100 * (1 - volume.Errors / volume.Calls)
volume['% of all errors'] = 100 * volume.Errors / len(errors)
display(volume.round(1).fillna('—'))
```

### 4. Which mistakes repeat most often?

Read each row as **Actual → Predicted**. A count of 8 out of 20 actual calls means 40% of that ID went to this one wrong ID. **Reverse** counts mistakes in the opposite direction. **Groups** counts independent conversation groups behind the errors.

Start with large counts across several groups. When both directions are common, compare how the two IDs are defined. **Max gain (pp)** is the change in accuracy in percentage points if every error in this direction were fixed and nothing else changed.

```
pairs = (errors.groupby(['Actual', 'Predicted'])
         .agg(Errors=('group_id', 'size'), Groups=('group_id', 'nunique'))
         .reset_index().sort_values('Errors', ascending=False, kind='stable'))
pairs.index = pd.RangeIndex(1, len(pairs) + 1, name='Rank')
pairs['Actual calls'] = pairs.Actual.map(support.Validation)
pairs['% of actual'] = 100 * pairs.Errors / pairs['Actual calls']
counts = pd.crosstab(calls.Actual, calls.Predicted).reindex(
    index=trained_classes, columns=trained_classes, fill_value=0)
pairs['Reverse'] = [counts.loc[b, a] for a, b in zip(pairs.Actual, pairs.Predicted)]
pairs['Max gain (pp)'] = 100 * pairs.Errors / n

print(f'Distinct confusion pairs: {len(pairs)}  |  Total errors: {len(errors)}')
display(pairs.head(10).round(2))
```

### 5. Where do those IDs get confused?

Only IDs from the **six highest-ranked pairs** appear on both axes. Read across a row from the actual ID to the predicted ID. Blue diagonal cells are correct calls. Orange cells are errors, with darker shades for larger counts. Blanks mean zero.

Predictions outside this selection are hidden, so a row can add up to less than its full validation count. Use the table above for rates.

```
ids = pd.unique(pairs[['Actual', 'Predicted']].head(6).to_numpy().ravel())
if len(ids):
    grid = counts.loc[ids, ids].to_numpy()
    diagonal = np.eye(len(ids), dtype=bool)
    fig, ax = plt.subplots(figsize=(6.6, 5.6))
    largest_error = grid[~diagonal].max()
    ax.imshow(diagonal, cmap='Blues', vmin=0, vmax=3)
    ax.imshow(np.ma.masked_where(diagonal | (grid == 0), grid),
              cmap='Oranges', vmin=0, vmax=1.25 * largest_error)
    for i, j in zip(*np.nonzero(grid)):
        dark = i != j and grid[i, j] >= 0.85 * largest_error
        ax.text(j, i, grid[i, j], ha='center', va='center', color='white' if dark else '#12364B')
    ax.set(xticks=range(len(ids)), yticks=range(len(ids)), xlabel='Predicted ID1', ylabel='Actual ID1')
    ax.set_xticklabels(ids)
    ax.set_yticklabels(ids)
    ax.set_xticks(np.arange(len(ids) - 1) + 0.5, minor=True)
    ax.set_yticks(np.arange(len(ids) - 1) + 0.5, minor=True)
    ax.grid(which='minor', color='white', linewidth=1.4)
    ax.tick_params(which='minor', length=0)
    plt.tight_layout()
    plt.show()
else:
    print('No validation errors to plot.')
```

### 6. Are the errors concentrated in a few pairs?

Start at the left with the most frequent mistake, then add the next most frequent one. The curve shows the share of **all errors** covered so far. Each direction counts separately. The dot marks the first point at or above 50%.

If the line climbs quickly, a few pairs are worth reviewing first. If it takes many pairs to cover half the mistakes, look for patterns across IDs, such as limited training data.

```
if len(errors):
    covered = 100 * pairs.Errors.cumsum() / len(errors)
    halfway = covered[covered >= 50].index[0]
    print(f'Number of ranked pairs needed to cover half the errors: {halfway}')
    cutoffs = sorted({min(k, len(pairs)) for k in [1, 5, 10, 20, 30]})
    totals = pd.DataFrame({'Errors covered': pairs.Errors.cumsum(), 'Share %': covered})
    totals.index.name = 'Top pairs'
    display(totals.loc[cutoffs].round(1))

    fig, ax = plt.subplots(figsize=(8, 3.1))
    ax.plot([0, *covered.index], [0, *covered], color='#23648B', linewidth=2.4)
    ax.axhline(50, color='#8797A2', linestyle='--', linewidth=1)
    ax.scatter(halfway, covered.loc[halfway], color='#D16632', zorder=3)
    ax.set(xlabel='Number of ranked pairs included', ylabel='Errors covered (%)',
           xlim=(0, len(pairs)), ylim=(0, 105), yticks=[0, 25, 50, 75, 100])
    ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
    plt.tight_layout()
    plt.show()
else:
    print('No validation errors to rank.')
```

### 7. How much could fixing one mistake help?

Choose a **rank** from section 4. The table shows the current result, a partial fix and the maximum gain for that direction. Change `fixed` and `new_errors` to try your own scenario. A new error means a previously correct call became wrong.

These are arithmetic scenarios on this validation set. They show how much a change could be worth before you spend time building it. They cannot tell you whether a model change will achieve it.

```
rank = 1
new_errors = 0

if len(pairs):
    assert rank in pairs.index, f'Choose a rank from 1 to {len(pairs)}.'
    pair = pairs.loc[rank]
    available = int(pair.Errors)
    fixed = (available + 1) // 2   # Half, rounded up. Or enter a number from 0 to available.
    assert 0 <= fixed <= available and 0 <= new_errors <= n - len(errors)
    print(f'Actual ID {int(pair.Actual)} → predicted ID {int(pair.Predicted)}  |  Errors: {available}')

    impact = pd.DataFrame({'Fixed': [0, fixed, available], 'New errors': [0, new_errors, 0]},
                          index=['Current model', 'Your scenario', 'Best case for this pair'])
    impact['Net fixes'] = impact.Fixed - impact['New errors']
    impact['Gain (pp)'] = 100 * impact['Net fixes'] / n
    impact['Accuracy %'] = accuracy + impact['Gain (pp)']
    display(impact.round(2))
else:
    print('No errors to correct.')
```

