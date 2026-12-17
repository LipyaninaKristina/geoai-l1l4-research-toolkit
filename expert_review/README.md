# Expert documentary assessment / Документальна експертна перевірка

Three co-authors completed the same 36-case questionnaire on 10–14 December 2026 (108 records, 540 raw fields). The model outputs and verification decisions were withheld. This is internal documentary assessment, not independent external validation or independent manual recalculation. / Троє співавторів заповнили однакові анкети на 36 завдань 10–14 грудня 2026 р. (108 записів, 540 полів). Відповіді моделей та рішення верифікації приховано. Це внутрішня документальна перевірка, а не незалежна зовнішня валідація чи самостійний ручний перерахунок.

- `Expert_Questionnaire_EN_UA.docx`: original blank bilingual instrument / незаповнена двомовна форма.
- `completed_EN_UA/`: three bilingual Word transcriptions; original Ukrainian comments and ratings preserved, English translations added after submission / три двомовні транскрипції; українські зауваження й оцінки збережено, англійський переклад додано після подання.
- `results/ratings_EN_UA.csv`: coded case-level data with EN/UA comments / кодовані оцінки за кейсами та двомовні зауваження.
- `results/summary.json`: counts, exact pairwise agreement, nominal and ordinal Krippendorff alpha, descriptive statistics / частоти, попарна узгодженість, коефіцієнти α та описова статистика.
- `results/reference_recheck.json`: CPU-only recheck of 120 frozen TEST references / повторна перевірка 120 еталонів без викликів мовних моделей.

## Reproduce / Відтворення

From the repository root / З кореня репозиторію:

```sh
python expert_review/results/analyze_expert_ratings.py
python expert_review/results/check_reference_comments.py data/02_benchmark.zip
```

The first script uses only the Python standard library. The second requires `networkx`. Neither calls language models. / Перший скрипт використовує стандартну бібліотеку Python, другий потребує `networkx`. Виклики мовних моделей відсутні.

Raw D responses are retained; only six dynamic routing cases (18 ratings) enter D statistics. Sixty affirmative and 30 NA entries on other cases are excluded by design. The uncertainty category `?` remains distinct. Alpha for B is undefined because all ratings are identical. The repeated calculation does not change the expert ratings and does not establish the accuracy of cartographic scale bars. / Початкові оцінки D збережено; аналіз D охоплює лише 6 динамічних завдань (18 оцінок). 60 позитивних та 30 незастосовних записів для інших завдань виключено. Код `?` є окремою категорією. α для B не визначається через відсутність варіації. Повторний контроль не змінює оцінки експертів і не підтверджує точність масштабних лінійок карт.

The case-level records are coded, not fully anonymous. Consent for public dissemination of the named bilingual transcriptions and coded assessment records has been confirmed by the authors. Original signed forms are not included. / Записи кодовані, а не повністю анонімні. Автори підтвердили погодження експертами публічного поширення іменних двомовних транскрипцій та кодованих оцінок. Оригінальні підписані форми не входять до пакета.
