# أسئلة وأجوبة لمناقشة الدكتور: FedKG-Maint (Federated Predictive Maintenance + KG + LLM)

> هذا الملف للتحضير للمناقشة الشفوية. كل الأرقام من [RESULTS.md](RESULTS.md) و[DISCUSSION_NOTES.md](DISCUSSION_NOTES.md)، وهي مأخوذة من [`results/tables/RESULTS_TABLES.md`](../results/tables/RESULTS_TABLES.md).
> المصطلحات العلمية مكتوبة بالإنجليزية كما هي، ومعها تعريفها بالإنجليزية وشرحها بالعربية.
> علامة **(مُختبَر)** تعني نتيجة قسناها في المشروع. علامة **(تحليل)** تعني استنتاجًا لم نختبره، فقُلها للدكتور بهذا الوضوح.
> RMSE بالـ cycles: كلما كان أصغر كان أفضل. PR-AUC وF1: كلما كان أكبر كان أفضل.

## المحتويات

1. [المشروع في 30 ثانية](#1-المشروع-في-30-ثانية)
2. [قاموس المصطلحات (Glossary)](#2-قاموس-المصطلحات-glossary)
3. [البيانات والمصانع والـ preprocessing](#3-البيانات-والمصانع-والـ-preprocessing)
4. [الـ models والطرق: كيف تعمل؟ لماذا؟ أفضل وأسوأ حالة](#4-الـ-models-والطرق-كيف-تعمل-لماذا-أفضل-وأسوأ-حالة)
5. [المقارنة: الأفضل، الأسوأ، وأفضل trade-off](#5-المقارنة-الأفضل-الأسوأ-وأفضل-trade-off)
6. [الخصوصية (Privacy)](#6-الخصوصية-privacy)
7. [الـ Knowledge Graph والـ LLM explanations](#7-الـ-knowledge-graph-والـ-llm-explanations)
8. [أسئلة "ماذا لو؟" (What if)](#8-أسئلة-ماذا-لو-what-if)
9. [أسئلة صعبة متوقعة من الدكتور](#9-أسئلة-صعبة-متوقعة-من-الدكتور)
10. [أرقام يجب حفظها](#10-أرقام-يجب-حفظها)
11. [القيود والعمل المستقبلي](#11-القيود-والعمل-المستقبلي)

---

## 1. المشروع في 30 ثانية

عدة مصانع تتعلم **model واحد** للتنبؤ بالأعطال **بدون مشاركة البيانات الخام** (Federated Learning).
كل مصنع يدرّب محليًا ويرسل فقط تحديث الـ parameters. السيرفر يجمعها (FedAvg أو FedProx) ويرسل الـ model الجديد.
في وضع الخصوصية التحديث يُقصّ (clip) ويُضاف له noise (Differential Privacy) ويُقنّع (Secure Aggregation).
بعد التنبؤ: Integrated Gradients يعطي الدليل (أي sensors أثرت)، والـ Knowledge Graph المحلي يعطي الحقائق، وLLM محلي (qwen2.5:3b) يكتب شرحًا يستشهد بكل ادعاء كـ `[E#]` أو `[F#]`.

البيانات: NASA C-MAPSS (تنبؤ الـ Remaining Useful Life) وMicrosoft Azure PdM (عطل مكوّن خلال 24 ساعة). في كل dataset يوجد **مصنع محجوز لا يشارك في التدريب أبدًا** (held-out factory).

**الرسالة الأساسية:**
1. الـ federation تعمّم على مصنع جديد: RMSE 17.40 مقابل 23.90 للتدريب المحلي.
2. الـ label skew يكسر FedAvg على Azure، وFedProx يصلحه (0.681 → 0.986).
3. الـ per-operating-condition normalisation هو أهم خطوة preprocessing (17.14 مقابل 37.51 بدونه).
4. الـ client-level DP يحتاج مصانع كثيرة؛ مع 3 مصانع يدمّر الدقة عند ε معقول.
5. الـ KG يجعل الأفعال المقترحة من الـ LLM صحيحة (0.90 و1.00 مقابل 0.00 و0.40 بدونه).

---

## 2. قاموس المصطلحات (Glossary)

### Federated Learning

| Term | English definition | الشرح بالعربية |
|---|---|---|
| Federated Learning (FL) | Several clients train one shared model; raw data never leaves each client, only model updates are sent. | تدريب model مشترك بدون نقل البيانات. فقط التحديثات تتحرك. |
| Client / silo | A participant that holds its own data; here, a factory. | المشارك (المصنع). |
| Server | Coordinates training: sends the global model and aggregates updates. | المنسّق: يرسل الـ model ويجمع التحديثات. |
| Cross-silo vs cross-device FL | Few reliable organisations (silos) vs many unreliable devices (phones). | مصانع قليلة موثوقة مقابل آلاف الأجهزة. مشروعنا cross-silo. |
| Communication round | Server sends the model; clients train locally; server aggregates. | جولة واحدة: إرسال، تدريب محلي، تجميع. عندنا 30 جولة. |
| Local epochs (E) | Passes over local data per round. | عدد مرات المرور على البيانات المحلية في كل جولة. |
| FedAvg | The global model is the sample-weighted average of the client models: w = Σ (n_k / n) · w_k. | متوسط موزون للـ models حسب عدد العينات. |
| FedProx | FedAvg plus a proximal term μ/2 · ‖w − w_global‖² in each client's loss. | يضيف عقوبة على الابتعاد عن الـ global model، فيقل الـ client drift. استخدمنا μ = 0.01. |
| Client drift | Local models move toward their own optimum and away from the global one, especially with non-IID data. | انحراف كل مصنع نحو مصلحته الخاصة. |
| Non-IID data | Clients' data come from different distributions. | بيانات المصانع ليست من نفس التوزيع. |
| Label skew | Clients have different label distributions (e.g. a failure class missing at some clients). | توزيع الـ labels مختلف. عندنا: مصنعان لم يريا عطل comp3 أبدًا. |
| Feature / covariate skew | Clients have different input distributions. | المدخلات مختلفة (ظروف تشغيل، أنماط أعطال). |
| Personalisation (FedAvg + FT) | Each client fine-tunes the global model on its own data. | كل مصنع يضبط الـ model على بياناته (5 epochs) ويحتفظ به فقط إذا تحسّن الـ validation. |
| Local-only | Each client trains alone on its own data. | كل مصنع يتدرب وحده. |
| Centralised (pooled) | All raw data in one place; violates privacy; the upper reference. | كل البيانات في مكان واحد. مرجع أعلى، لكنه ينتهك الخصوصية. |
| Held-out factory | A site that never takes part in training; it tests generalization to a new client. | مصنع جديد لا يشارك في التدريب، لاختبار التعميم. |
| Dirichlet partition (α) | Client data proportions drawn from Dir(α); small α means more heterogeneous clients. | طريقة لتوزيع البيانات. α صغير = مصانع مختلفة جدًا. |
| Jensen–Shannon divergence | A symmetric, bounded measure of the difference between two distributions. | مقياس للاختلاف بين توزيعين. استخدمناه كـ JS index للـ heterogeneity. |

### الصيانة التنبؤية والبيانات

| Term | English definition | الشرح بالعربية |
|---|---|---|
| Predictive maintenance (PdM) | Predicting failures from sensor data, to maintain before the failure happens. | توقّع الأعطال قبل حدوثها من بيانات الـ sensors. |
| Remaining Useful Life (RUL) | Number of cycles left before failure. | عدد الدورات المتبقية قبل العطل. |
| C-MAPSS | NASA turbofan engine degradation simulator; sub-datasets FD001–FD004. | بيانات محاكاة لمحركات طائرات من NASA. |
| Operating condition / regime | A flight setting (altitude, Mach, throttle). FD002 and FD004 have six. | ظروف التشغيل. FD002 وFD004 فيهما 6 ظروف. |
| Fault mode | The type of degradation: HPC only, or HPC + fan. | نوع العطل. FD003 وFD004 فيهما نوعان. |
| HPC / LPC / fan | High-Pressure Compressor / Low-Pressure Compressor / fan modules of the engine. | أجزاء المحرك. |
| Piecewise-linear RUL cap | Clip the target at 125 cycles, because early wear is not observable. | الـ RUL الأعلى من 125 يُعتبر 125، لأن التآكل المبكر لا يظهر في الـ sensors. |
| Sliding window | The last 30 cycles of sensor readings form one input sequence. | آخر 30 دورة = مدخل واحد للـ LSTM. |
| Z-normalisation | (x − mean) / std. | التطبيع المعياري. |
| Per-condition normalisation | Separate mean and std for each operating regime, computed by each factory. | تطبيع منفصل لكل ظرف تشغيل، وكل مصنع يحسب إحصائياته بنفسه. |
| Federated sensor vote | Each site sends one bit per sensor (informative or not); the server keeps the majority. | كل مصنع يصوّت ببِت واحد لكل sensor. النتيجة: نفس الـ 14 sensor المستخدمة في الأبحاث. |
| Azure PdM | Microsoft's synthetic predictive maintenance dataset: telemetry, errors, maintenance, failures for 100 machines of 4 models. | بيانات اصطناعية من Microsoft. كل machine model = مصنع. |
| Telemetry | Continuous sensor streams: volt, rotate, pressure, vibration. | قراءات مستمرة. |
| Error code | A logged machine error (error1–error5). | أخطاء مسجلة في الآلة. |

### الـ models والمقاييس

| Term | English definition | الشرح بالعربية |
|---|---|---|
| LSTM | Long Short-Term Memory: a recurrent network with gates that keep long-range information in sequences. | شبكة متكررة للتسلسلات الزمنية. عندنا 2 × 64 للـ C-MAPSS. |
| MLP | Multi-Layer Perceptron: a feed-forward network. | شبكة عادية. عندنا للـ Azure: 26 feature → 64 → 64 → 4 outputs. |
| Multi-label classification | Several independent yes/no outputs (one per component). | 4 مخرجات مستقلة: هل سيتعطل كل مكوّن خلال 24 ساعة؟ |
| Class weighting (pos_weight) | Weighting rare positive labels more in the loss. | وزن أكبر للأعطال النادرة (حد أقصى 50). |
| Adam | An optimizer with an adaptive step size per parameter. | خوارزمية تحسين. lr = 1e-3، batch 256. مهمة جدًا لتفسير فشل FedAvg على Azure. |
| RMSE | Root Mean Squared Error. | جذر متوسط مربع الخطأ (بالـ cycles). |
| NASA score | The PHM08 asymmetric score: late predictions are penalised more than early ones. | مقياس يعاقب التنبؤ المتأخر أكثر، لأن التأخر أخطر. |
| PR-AUC | Area under the precision–recall curve; good for rare positives. | مقياس جيد عندما تكون الأعطال نادرة. الـ no-skill = 0.017 هنا. |
| F1 | Harmonic mean of precision and recall. | المتوسط التوافقي للدقة والاسترجاع. |
| Constant predictor | A model-free baseline that always predicts the same value. | يتنبأ بنفس القيمة دائمًا. الحد الأدنى للمعنى (43.25 على FD004). |
| Paired t-test | Tests the mean of paired differences (same seeds). | اختبار إحصائي على الفروق بنفس الـ seeds. |
| Holm correction | Adjusts p-values for multiple comparisons. | تصحيح الـ p-values عند إجراء مقارنات كثيرة. |
| Wilcoxon / McNemar tests | Paired non-parametric test / paired test for binary outcomes. | اختبارات مقارنة لشروط الـ explanations. |

### الخصوصية

| Term | English definition | الشرح بالعربية |
|---|---|---|
| Differential Privacy (DP) | A guarantee that the output changes little whether or not one unit's data is included. | ضمان رياضي: وجود أو غياب بيانات وحدة واحدة لا يغيّر النتيجة كثيرًا. |
| ε (epsilon) | The privacy budget; smaller ε means stronger privacy. | ميزانية الخصوصية. أصغر = خصوصية أقوى. "معقول" = أرقام فردية تقريبًا. |
| δ (delta) | Small probability that the ε guarantee fails. We use 1e-5. | احتمال صغير لفشل الضمان. |
| Client-level DP | The protected unit is a whole client (factory). | نحمي مساهمة المصنع كله. ضمان قوي جدًا. |
| Record-level DP / DP-SGD | The protected unit is one record; per-example gradient clipping and noise inside training. | نحمي سجلًا واحدًا (محرك أو يوم آلة). الأنسب للـ cross-silo، ولم ننفذه. |
| DP-FedAvg | Clip each client update to norm C, add Gaussian noise to the sum (McMahan et al., 2018). | FedAvg مع قص وnoise. |
| Clipping norm (C) | Maximum L2 norm of a client update. We use 1.0. | الحد الأقصى لحجم تحديث المصنع. |
| Noise multiplier (σ) | Noise std on the sum is σ · C. | معامل الـ noise. |
| Rényi DP accountant | Tracks the privacy loss over rounds using Rényi divergence, then converts to (ε, δ). | يحسب الـ ε الكلي على 30 جولة. |
| Secure Aggregation (SecAgg) | A protocol where the server learns only the sum of updates, not each one. | السيرفر يرى المجموع فقط. |
| Pairwise masking | Each pair of clients shares a random mask; one adds it and the other subtracts it, so masks cancel in the sum. | قناع عشوائي يُضاف عند مصنع ويُطرح عند آخر، فيختفي في المجموع. في ℤ₂⁶⁴. |
| Honest-but-curious server | Follows the protocol but tries to learn from what it sees. | سيرفر يتبع القواعد لكنه فضولي. |
| Membership Inference Attack (MIA) | Guess whether a record was in the training set, e.g. from its loss (Yeom et al., 2018). | هجوم يحاول معرفة هل سجل معين كان في التدريب. AUC 0.5 = لا تسريب. |
| Gradient inversion | Reconstructing training inputs from gradients or updates (Zhu et al., 2019). | استرجاع البيانات من التحديثات. |

### الـ KG والـ explanations

| Term | English definition | الشرح بالعربية |
|---|---|---|
| Knowledge Graph (KG) | Entities connected by typed relations (triples: head, relation, tail). | شبكة معرفة: كيانات وعلاقات. |
| Ontology / schema | The allowed entity types and relation signatures. | تعريف الأنواع والعلاقات المسموحة. مثلًا `MONITORS: Sensor → Component`. |
| Relations used | MONITORS, AFFECTS, HAS_SYMPTOM, PRECEDES, MITIGATED_BY. | علاقات: يراقب، يؤثر على، له عَرَض، يسبق، يُعالَج بـ. |
| Support / confidence / lift | Association-rule statistics; lift > 1 means the error appears before the failure more than by chance. | مقاييس قوة العلاقة بين خطأ وعطل. مثلًا error5 → comp4 lift ≈ 78. |
| Retrieval (RAG) | Fetch relevant facts and give them to the LLM as context. | جلب الحقائق المناسبة وإعطاؤها للـ LLM. |
| Grounding | Making the LLM's claims rest on given evidence and facts. | ربط كلام الـ LLM بالدليل والحقائق. |
| Hallucination | The LLM states things that are not supported. | الـ LLM يخترع أشياء. |
| Integrated Gradients (IG) | Attribution = (x − x′) × average gradient along the straight path from a baseline x′ to x. | طريقة لمعرفة أثر كل مدخل على التنبؤ. استخدمنا 32 خطوة. |
| Completeness axiom | IG attributions sum to f(x) − f(baseline). | مجموع الأثر = التنبؤ − تنبؤ الـ baseline. عندنا test لهذا. |
| Faithfulness | The explanation restates the model's prediction correctly. | الشرح يذكر التنبؤ الصحيح. |
| Citation validity | Cited IDs exist among the given evidence and facts. | الاستشهادات موجودة فعلًا. |
| KG-correct action | A recommended action that matches a MITIGATED_BY fact. | الفعل المقترح مدعوم بحقيقة في الـ KG. |
| Temperature 0 | Deterministic, greedy LLM decoding. | الـ LLM يختار دائمًا الكلمة الأعلى احتمالًا، فلا عشوائية. |

---

## 3. البيانات والمصانع والـ preprocessing

### س: كيف عرّفت المصانع؟ ولماذا هذا المصنع محجوز؟

**ج:**
- **C-MAPSS:** FD001 وFD002 وFD003 = مصانع التدريب؛ FD004 محجوز. FD004 فيه 6 ظروف تشغيل **و**نوعان من الأعطال. لا يوجد مصنع تدريب واحد فيه الاثنان: FD002 فيه الظروف، وFD003 فيه نوعا الأعطال. إذن الاختبار يقيس: هل الـ federation تجمع معرفة متكاملة؟
- **Azure:** كل machine model = مصنع. model1 وmodel3 وmodel4 للتدريب، وmodel2 محجوز لأنه (مثل model1) فيه أعطال comp3. أما model3 وmodel4 فلم يريا عطل comp3 أبدًا، وهذا label skew حقيقي.

### س: لماذا الـ per-operating-condition normalisation مهم جدًا؟

**ج:** في FD002 وFD004 مستوى الـ sensor يعتمد على ظرف الطيران أكثر بكثير من التآكل. بدون تطبيع لكل ظرف:
- scaler واحد على بيانات ظرف واحد (FD001) حوّل قراءات FD004 إلى z-scores بالآلاف، فكان RMSE في النسخة القديمة 9 112 840.
- **(مُختبَر)** الـ ablation: held-out RMSE لـ FedAvg من 17.14 إلى 37.51 بدونه (p = 0.0012).
نحدد الظرف من الـ 3 settings بأقرب مركز ظرف عام، وكل مصنع يحسب إحصائياته لكل ظرف بنفسه.

### س: كيف اخترتم الـ sensors بدون مشاركة البيانات؟

**ج:** الـ FL يحتاج نفس شكل المدخلات لكل المصانع. كل مصنع يصوّت ببِت واحد لكل sensor: هل هو غير ثابت داخل الظرف، و|corr(sensor, RUL)| ≥ 0.2؟ السيرفر يحتفظ بما حصل على الأغلبية.
النتيجة: نفس الـ 14 sensor المستخدمة في الأبحاث. وFD003 صوّت ضد BPR وW31 وW32، لأن نوعي العطل فيه يحركانها في اتجاهين متعاكسين. أي أن الـ heterogeneity ظاهر حتى في بِت واحد.

### س: ما الـ targets وبروتوكول الاختبار؟

**ج:**
- الـ RUL مقصوص عند 125 (Heimes 2008)، والنافذة 30 دورة.
- النتائج على **trajectories الاختبار الرسمية** (آخر نافذة لكل محرك) وملفات الـ RUL الرسمية، فالأرقام قابلة للمقارنة مع الأبحاث.
- الـ validation = 20% من محركات كل مصنع، مقسومة بالمحرك (لا تسريب على مستوى النوافذ).
- Azure: تقسيم زمني (التدريب حتى أغسطس، الـ validation سبتمبر وأكتوبر، الاختبار نوفمبر وديسمبر) مع فجوة 24 ساعة.

### س: كيف تضمن مقارنة عادلة؟

**ج:**
- نفس الـ compute لكل طريقة: R جولة × E epoch = عدد الـ epochs للـ local-only والـ centralised (30).
- نفس محركات الاختبار لكل طريقة.
- اختيار الـ model بالـ validation loss: أفضل epoch للتدريب المنفرد، وأفضل جولة للـ FL.
- نفس الـ hyperparameters لكل الطرق (Adam 1e-3، batch 256، LSTM 2 × 64) بدون ضبط لكل طريقة. هذا عادل لكنه ليس الأمثل لأي طريقة.

---

## 4. الـ models والطرق: كيف تعمل؟ لماذا؟ أفضل وأسوأ حالة

### 4.1 الـ predictors: LSTM وMLP

- **LSTM (C-MAPSS):** طبقتان × 64، dropout 0.2، ثم head (64 → 32 → 1)، وMSE loss. المدخل: نافذة 30 دورة × 14 sensor. حوالي 55 ألف parameter.
  **لماذا:** البيانات تسلسل زمني، والـ LSTM baseline معروف في الأبحاث (RMSE 14.51 إلى 15.13 في المدى المعتاد).
- **MLP (Azure):** 26 feature (rolling mean/std للـ telemetry على 3 و24 ساعة، عدد الأخطاء في 24 ساعة، أيام منذ آخر تبديل لكل مكوّن، عمر الآلة) → 64 → 64 → 4 مخرجات، مع BCE وclass weights.
  **لماذا:** الـ features جاهزة كجدول، والمشكلة multi-label، وMLP صغير يكفي.
- **ليس state of the art:** هذا مقصود. الهدف مقارنة طرق التدريب (FL مقابل غيره)، وليس أفضل model.

### 4.2 Local-only

- **كيف يعمل:** كل مصنع يدرّب وحده 30 epoch على بياناته.
- **لماذا:** الـ baseline الذي يجب أن نتفوق عليه حتى يكون للـ federation معنى.
- **أفضل حالة (مُختبَر):** على اختبار المصنع نفسه جيد جدًا: 14.52 ± 0.19 (نفس التوزيع وبيانات كافية: 80 إلى 208 محرك تدريب).
- **أسوأ حالة (مُختبَر):** على المصنع الجديد سيئ: 23.90 ± 1.06 على FD004. وأعلى تسريب في الـ MIA (AUC 0.628) لأنه overfit على بيانات صغيرة. وعلى Azure held-out PR-AUC 0.803 فقط.

### 4.3 Centralised (pooled)

- **كيف يعمل:** كل البيانات الخام في مكان واحد، scaler واحد على الكل، ثم تدريب عادي.
- **لماذا:** المرجع الأعلى الذي يطلبه المشروع، مع أنه ينتهك الخصوصية.
- **أفضل حالة (مُختبَر):** الأفضل على Azure (0.997 held-out)، والأفضل داخل الـ federation على C-MAPSS (14.51).
- **أسوأ حالة (مُختبَر):** على FD004 لم يكن أفضل من FedAvg (18.32 مقابل 17.40، الفرق ليس significant، p = 0.2558). والأهم: يحتاج نقل كل البيانات، وهذا ممنوع في الواقع.

### 4.4 FedAvg

- **كيف يعمل:** في كل جولة: السيرفر يرسل w؛ كل مصنع k يدرّب E epoch ويرسل w_k؛ السيرفر يحسب `w = Σ (n_k / n) · w_k`. 30 جولة، E = 1.
- **لماذا:** الخوارزمية الأساسية في الـ FL، بسيطة، والتواصل فقط parameters.
- **أفضل حالة (مُختبَر):** الأفضل على المصنع الجديد في C-MAPSS: 17.40 ± 0.61 مقابل 23.90 للـ local-only (Δ = −6.504، Holm p = 0.0010). وتسريب MIA أقل (0.554).
- **أسوأ حالة (مُختبَر):** يسقط على Azure بسبب الـ label skew: held-out PR-AUC 0.681، أقل حتى من الـ local-only (0.803). وداخل الـ federation ثمن صغير على C-MAPSS (15.13 مقابل 14.52)، متركز في FD003: 17.00 مقابل 14.07.

### 4.5 FedProx

- **كيف يعمل:** مثل FedAvg، لكن loss كل مصنع = loss العادي + `μ/2 · ‖w − w_global‖²`، مع μ = 0.01.
- **لماذا:** لعلاج الـ client drift مع البيانات non-IID.
- **أفضل حالة (مُختبَر):** يصلح Azure: held-out PR-AUC 0.986 ± 0.002 (+0.305 فوق FedAvg، Holm p < 1e-4)، قريب من الـ centralised (0.997).
- **أسوأ حالة (مُختبَر):** على C-MAPSS لا يساعد ولا يضر (test Δ = −0.059، p = 0.7046)، وheld-out أسوأ قليلًا (18.04 مقابل 17.40). ولا يتفوق على FedAvg في أي مستوى heterogeneity في تجربة Dirichlet.

### 4.6 FedAvg + FT (personalisation)

- **كيف يعمل:** بعد الـ federation، كل مصنع يضبط الـ global model لـ 5 epochs على بياناته، ويحتفظ به فقط إذا تحسّن الـ validation loss.
- **لماذا:** الحل الكلاسيكي لثمن الـ federation على المصانع المختلفة.
- **أفضل حالة (مُختبَر):** يعيد FD003 إلى 14.99 ± 0.46 (من 17.00). وعلى Azure test 0.994 (الأعلى).
- **أسوأ حالة:** لا يساعد المصنع الجديد، لأنه بدون labels ولا يستطيع الضبط. يستخدم الـ global model كما هو.

### 4.7 لماذا FedAvg يفشل على Azure وFedProx ينجح؟ (سؤال مهم جدًا)

**ج:**
1. model3 وmodel4 لم يريا عطل comp3 أبدًا، فالـ gradient لمخرج comp3 عندهما تقريبًا صفر.
2. مع **Adam**، الـ parameter الذي gradient-ه قريب من الصفر يتحرك مع ذلك حوالي learning rate في كل خطوة، لأن Adam يطبّع حجم الخطوة.
3. فكل جولة يسحب هذان المصنعان مخرج comp3 للأسفل، وFedAvg يكبت comp3 في model1 وفي model2 المحجوز.
4. العلامة في الـ logs: الـ validation loss الفيدرالي لـ FedAvg أقل ما يكون بعد الجولة 1 ثم يرتفع كل جولة، فالـ model selection يختار الجولة 1 (model تقريبًا غير مدرَّب).
5. الـ proximal term في FedProx يسيطر بالضبط على هذه الإحداثيات ذات الـ gradient القريب من الصفر ويثبّتها. هذه مشكلة الـ client drift الكلاسيكية التي صُمم FedProx لها، على label skew حقيقي.

---

## 5. المقارنة: الأفضل، الأسوأ، وأفضل trade-off

### C-MAPSS (5 seeds)

| Method | Test RMSE ↓ | Held-out FD004 RMSE ↓ | MIA AUC |
|---|---|---|---|
| Local-only | 14.52 ± 0.19 | 23.90 ± 1.06 | 0.628 ± 0.060 |
| Centralized (pooled) | **14.51 ± 0.45** | 18.32 ± 0.45 | 0.589 ± 0.032 |
| FedAvg | 15.13 ± 0.19 | **17.40 ± 0.61** | 0.554 ± 0.036 |
| FedAvg + FT | 14.70 ± 0.49 | = FedAvg | = FedAvg |
| FedProx (μ = 0.01) | 15.07 ± 0.25 | 18.04 ± 0.71 | **0.526 ± 0.036** |
| Constant predictor | 42.45 | 43.25 | – |

### Azure (5 seeds)

| Method | Test PR-AUC ↑ | Held-out PR-AUC ↑ | Held-out F1 ↑ |
|---|---|---|---|
| Local-only | 0.989 ± 0.005 | 0.803 ± 0.023 | 0.818 ± 0.006 |
| Centralized (pooled) | 0.992 ± 0.001 | **0.997 ± 0.002** | **0.968 ± 0.015** |
| FedAvg | 0.901 ± 0.008 | 0.681 ± 0.020 | 0.708 ± 0.013 |
| FedAvg + FT | **0.994 ± 0.003** | = FedAvg | = FedAvg |
| FedProx (μ = 0.01) | 0.986 ± 0.001 | 0.986 ± 0.002 | 0.824 ± 0.030 |

### س: ما أفضل طريقة؟

**ج:**
- **بدون قيود خصوصية:** centralised (الأفضل على Azure، ومساوٍ تقريبًا على C-MAPSS). لكنه ممنوع في الواقع.
- **مع الخصوصية، على المصنع الجديد:** FedAvg على C-MAPSS (17.40)، وFedProx على Azure (0.986).
- **مع الخصوصية، على المصانع المشاركة:** FedAvg + FT (يعيد معظم الثمن المحلي).

### س: ما أسوأ طريقة؟

**ج:**
- **على المصنع الجديد في C-MAPSS:** local-only (23.90)، أي بدون federation لا يوجد تعميم.
- **على Azure:** FedAvg (0.681 held-out، و0.901 test)، بسبب الـ label skew + Adam.
- **في الخصوصية:** DP بـ ε معقول (10.4) مع 3 مصانع: أسوأ من الـ constant predictor.

### س: ما أفضل trade-off؟

**ج:** **FedProx** هو الاختيار الآمن الافتراضي:
- على Azure يصلح الـ label skew (0.986).
- على C-MAPSS تقريبًا مثل FedAvg (test 15.07 مقابل 15.13، الفرق ليس significant).
- أقل تسريب MIA (0.526).
- نفس تكلفة التواصل تمامًا، وتكلفة حسابية إضافية صغيرة جدًا.

ثم نضيف **FedAvg + FT** (أو FedProx + FT) للمصانع المشاركة، و**clipping فقط** (σ = 0) لأنه مجاني ويحدّ من أثر أي مصنع.

| الموقف | الاختيار |
|---|---|
| مصانع تختلف في المدخلات فقط (ظروف تشغيل) | FedAvg + per-condition normalisation |
| مصانع تختلف في الـ labels (أعطال مفقودة) | FedProx |
| نريد أفضل أداء على كل مصنع مشارك | + personalisation (FT) |
| نريد تقليل التواصل | E أكبر (E = 5: 8.0 MB بدل 40.2، مع held-out 18.63 بدل 17.14) |
| نريد خصوصية رسمية مع مصانع قليلة | record-level DP-SGD (عمل مستقبلي)، وليس client-level DP |
| شرح للمهندس | LLM + KG |

---

## 6. الخصوصية (Privacy)

### س: ما الذي يخرج من المصنع وما الذي يبقى؟

**ج:**

| يخرج | يبقى داخل المصنع |
|---|---|
| تحديث الـ parameters Δw (مقنّع مع SecAgg) | قراءات الـ sensors الخام، الـ labels، الأوقات |
| عدد العينات n_k (وزن FedAvg) | إحصائيات التطبيع لكل ظرف |
| رقم validation loss واحد لكل جولة | الـ validation split، الـ class weights |
| threshold واحد (Azure F1) | إحصائيات الـ KG المحلي |
| بِت واحد لكل sensor (التصويت) | الـ prompts والـ explanations |

الجزء المشترك العام هو الـ **schema**: شكل الأعمدة، الـ 6 ظروف تشغيل، معنى الـ sensors، الـ ontology، والحقائق من الأبحاث.

### س: ما الـ threat model؟

**ج:** السيرفر honest-but-curious: يتبع البروتوكول لكنه يريد أن يتعلم عن بيانات المصنع. المصانع honest. لا يوجد طرف خارجي يرى الاتصال (نفترض TLS).

### س: كيف يعمل الـ Secure Aggregation عندكم؟

**ج:** كل تحديث يُشفَّر fixed-point في ℤ₂⁶⁴. كل زوج مصانع يتشاركان قناعًا عشوائيًا: واحد يضيفه والآخر يطرحه. السيرفر يرى رفعات عشوائية، والمجموع فقط له معنى.
**(مُختبَر):** test يتحقق أن المجموع المقنّع = المجموع العادي (حتى 1e-6)، وأن الرفعة الواحدة غير مرتبطة بتحديثها.
**التبسيطات:** بذور الأزواج من RNG موثوق بدل Diffie–Hellman، ولا يوجد dropout recovery. Bonawitz et al. (2017) يعالجان الاثنين بـ secret sharing.

### س: كيف يعمل الـ DP عندكم؟

**ج:** DP-FedAvg:
1. كل تحديث يُقص إلى L2 ≤ C (C = 1.0، تقريبًا median حجم التحديث بعد الاستقرار).
2. كل مصنع يضيف `N(0, σ²C²/m)`، فالمجموع يحمل `N(0, σ²C²)`، أي أن مساهمة المصنع كله مخفية.
3. الـ noise الموزع آمن فقط لأن SecAgg يخفي التحديثات الفردية.
4. Rényi-DP accountant يعطي ε عند δ = 1e-5 على 30 جولة مع مشاركة كاملة (لا ندّعي subsampling amplification).
5. تحت DP نصدر **آخر** جولة، لأن اختيار أفضل جولة من الـ validation يصرف ميزانية غير محسوبة.

### س: ما نتيجة الـ DP؟

**ج (مُختبَر):**

| المصانع | σ | ε | Test RMSE |
|---|---|---|---|
| 3 | 0.0 (clip فقط) | ∞ | 15.86 |
| 3 | 0.1 | 1765.2 | 23.08 |
| 3 | 3.0 | 10.4 | 75.02 (أسوأ من constant 42.45) |
| 12 | 0.0 | ∞ | 15.37 |
| 12 | 0.3 | 254.4 | 20.64 |
| 12 | 3.0 | 10.4 | 72.87 |

- مع 3 مصانع، client-level DP بـ ε معقول يدمّر الدقة: الـ noise يجب أن يخفي مصنعًا كاملًا.
- الـ signal-to-noise للمجموع يتناسب مع `m / (σ√d)`، حيث m = عدد المصانع وd ≈ 55 ألف parameter. لذلك 12 مصنعًا يتحملون noise أكثر بـ 3 مرات.
- الـ clipping وحده مجاني بل ينظّم: held-out 16.21 مقابل 17.40 لـ FedAvg.
- على Azure نفس الصورة: σ = 1.0 (ε = 41.3) يترك PR-AUC 0.119، قريب من الـ no-skill (0.017).

### س: لماذا ε كبير جدًا؟

**ج:** client-level DP مع 3 مصانع يحتاج noise ضخمًا لـ ε صغير. الجدول يعرض المنحنى كله. الاستنتاج الصادق: في الـ cross-silo استخدم record-level DP-SGD داخل كل مصنع. الـ client-level DP صُمم للـ cross-device مع آلاف الأجهزة.

### س: ما الذي يمكن أن يتسرب مع ذلك؟

**ج:**
- **التحديثات:** gradient inversion. SecAgg يخفي الفردي، وDP يحدّ مما يكشفه المجموع.
- **الـ model المنشور:** membership inference. قسناه: الـ centralised والـ local-only يسربان أكثر.
- **بنية التحديث:** الـ label skew ظاهر: مصنع لم يرَ comp3 يدفع مخرجه للأسفل دائمًا. مخفي عن السيرفر بـ SecAgg، لكن ليس عن الـ model النهائي.
- **n_k:** يكشف حجم المصنع. أوزان متساوية تحت DP.
- **الـ validation loss والـ threshold:** رقم واحد لكل جولة، غير محسوب في ε (قيد مذكور).
- **بِتات التصويت:** تصويت FD003 يكشف أن فيه نوعين من الأعطال.
- **الـ KG المحلي لو شُورك:** أعداد الأعطال والـ lifts معلومات تجارية حساسة. لذلك **لا نشارك الـ KG المحلي أبدًا**.

---

## 7. الـ Knowledge Graph والـ LLM explanations

### س: كيف بنيت الـ KG؟

**ج:**
1. **Ontology** (`kg/schema.py`): أنواع الكيانات Machine وMachineModel وComponent وSensor وErrorCode وFailureMode وMaintenanceAction وOperatingCondition. كل علاقة لها توقيع (مثل `MONITORS: Sensor → Component`)، والكتابة التي تخالفه مرفوضة. وكل حقيقة لها `source`.
2. **حقائق من الأبحاث** (`kg/domain.py`): روابط sensor → module من Saxena et al. (2008)، ونوعا العطل من readme الـ dataset، وأفعال صيانة عامة (borescope inspection، compressor wash، module overhaul، fan-blade inspection).
3. **تنقيب محلي** (`kg/builder.py`) من سجلات المصنع في فترة التدريب فقط:
   - C-MAPSS: الأعراض = sensors يرتبط تطبيعها بالـ RUL، مع الاتجاه والقوة.
   - Azure: أخطاء تظهر أكثر في الـ 24 ساعة قبل العطل (support، confidence، lift)، وتغيرات الـ telemetry، ونسب الإصلاح، وتاريخ أعطال كل آلة.
   - مثال: الـ KG وجد error1 → comp1 (lift ≈ 32) وerror5 → comp4 (lift ≈ 78).
4. **Retrieval** (`kg/retrieval.py`): نبدأ من نمط العطل المتوقع والكيانات خلف أهم المدخلات، ونتوسع hop واحد، بترتيب ثابت، فتكون الـ IDs F1…Fn مستقرة.

### س: كيف يعمل الشرح؟

**ج:**
1. **الدليل:** Integrated Gradients (32 خطوة) مقابل baseline كله أصفار، وهذا بعد التطبيع المحلي يعني "كل مدخل في مستواه الطبيعي في هذا المصنع". الـ completeness مختبَر: مجموع الأثر = f(x) − f(baseline).
2. **الحقائق:** من الـ KG المحلي.
3. **الـ LLM:** qwen2.5:3b محليًا عبر Ollama، بـ temperature 0، ويجب أن يستشهد بكل ادعاء `[E#]` أو `[F#]` وينسخ الأفعال حرفيًا.

### س: ما الشروط الثلاثة التي قارنتها؟

**ج (مُختبَر، 30 تنبؤ لكل dataset):**

| | Unsupported entities | KG-correct actions | Citation validity | Restates prediction |
|---|---|---|---|---|
| C-MAPSS، LLM + KG | 0.00 | 0.90 | 1.00 | 1.00 |
| C-MAPSS، LLM بدون KG | 0.03 | 0.00 | 1.00 | 1.00 |
| C-MAPSS، template | 0.00 | 1.00 | 1.00 | 1.00 |
| Azure، LLM + KG | 0.00 | 1.00 | 1.00 | 1.00 |
| Azure، LLM بدون KG | 0.00 | 0.40 | 1.00 | 1.00 |
| Azure، template | 0.00 | 1.00 | 1.00 | 1.00 |

- **الأفضل:** الـ template مثالي في الـ grounding بالتصميم، لكنه أقل قابلية للقراءة (حوالي 4 أفعال لكل إجابة مقابل 1 للـ LLM).
- **الأسوأ:** LLM بدون KG: يقترح أفعالًا عامة أو خاطئة، مثل "Replace the Ps30 sensor" (يعتبر الـ sensor الذي يظهر العَرَض هو القطعة المعطلة).
- **أفضل trade-off:** LLM + KG: قابل للقراءة ومدعوم بالحقائق (0.90 و1.00).
- **الصدق:** حتى بدون KG، الـ LLM الصغير نادرًا ما يخترع مكونات أو sensors، لأن الـ prompt يعطيه دليلًا منظمًا وtemperature 0. أثر الـ KG القابل للقياس على **الأفعال**. فرق الكيانات غير significant (McNemar p = 0.125).

### س: لماذا 0.90 وليس 1.00 على C-MAPSS؟

**ج:** 3 من 30 إجابة، كلها من محركات FD003 وFD004 (نوعا عطل). أقوى دليل كان T24 (حرارة مخرج الـ LPC)، فاتبع الـ LLM **موقع** الـ sensor واقترح "Inspect the LPC"، وهذا ليس فعلًا في الـ KG. الفحص الآلي يكتشف هذا. **(تحليل):** prompt أشد أو constrained decoding على قائمة أفعال الـ KG يزيل المشكلة.

### س: لماذا Integrated Gradients وليس SHAP؟

**ج:** IG دقيق للـ models القابلة للاشتقاق، ورخيص (forward/backward واحد batched)، ويحقق الـ completeness. SHAP على تسلسلات 30 × 14 مكلف وتقريبي.

### س: لماذا LLM صغير ومحلي؟

**ج:** الشروح تقتبس إحصائيات محلية، فيجب أن تبقى في المصنع. نموذج 3B يعمل على GPU لابتوب، وقابل للتكرار (seed ثابت، temperature 0). والـ backend قابل للتبديل.

### س: هل عملت human evaluation؟

**ج:** لا. جهزنا ورقة blinded بـ 20 عنصرًا (تقييم 1 إلى 5 للصحة والفائدة والوضوح) مع مفتاح إجابات منفصل في `results/explanations/*_human_eval_sheet.csv`، لكن **لم ننفذها**. قُل هذا بوضوح.

---

## 8. أسئلة "ماذا لو؟" (What if)

### س: ماذا لو زاد عدد المصانع؟

**ج (مُختبَر):** مع نفس البيانات موزعة على 3 و6 و12 مصنعًا، الـ held-out RMSE يتحرك أقل من دورة (17.14، 17.29، 17.88)، والتواصل يكبر خطيًا (40.2، 80.5، 160.9 MB). ومع DP، المصانع الأكثر تتحمل noise أكثر بكثير.

### س: ماذا لو زادت الـ heterogeneity؟

**ج (مُختبَر):** مع Dirichlet α من 0.1 إلى 100 على 6 مصانع، دقة داخل الـ federation لا تتغير تقريبًا، وFedProx لا يفيد على C-MAPSS. لكن على المصنع الجديد اتجاه ثابت (بدون اختبار significance، 3 seeds): كلما كانت بيانات كل مصنع أنقى، كان النقل أفضل (17.14 للتقسيم الطبيعي، ثم 18.01، 18.58، 18.83).
السبب المحتمل: المصنع الذي يخلط مصادر يطبّعها معًا، فيقترب من الإحصائيات المجمّعة.

### س: ماذا لو زدنا الـ local epochs لتقليل التواصل؟

**ج (مُختبَر):** نفس الحساب الكلي:

| E | Held-out RMSE | التواصل |
|---|---|---|
| 1 | 17.14 | 40.2 MB |
| 2 | 17.86 | 20.1 MB |
| 5 | 18.63 | 8.0 MB |

تواصل أقل بـ 5 مرات مقابل خسارة متوسطة. هذا الـ client drift trade-off المعتاد.

### س: ماذا لو لم نستخدم الـ per-condition normalisation؟

**ج (مُختبَر):** FedAvg held-out من 17.14 إلى 37.51، والـ centralised من 18.28 إلى 34.90. FedAvg يتأثر أكثر لأن scaler كل مصنع يحوّل **نفس** القراءة الفيزيائية إلى z-score مختلف، فتختلف المصانع في فضاء المدخلات.

### س: ماذا لو انقطع مصنع أثناء الجولة (dropout)؟

**ج (تحليل):** في نسختنا من SecAgg لا يوجد dropout recovery، فالأقنعة لن تُلغى والجولة تفشل. الحل في Bonawitz et al. (2017): secret sharing للبذور حتى يستطيع الباقون إزالة قناع المنقطع.

### س: ماذا لو كان أحد المصانع خبيثًا (Byzantine)؟

**ج (تحليل):** الـ threat model يفترض مصانع honest. الـ clipping يحدّ من أثر أي مصنع (حجم التحديث ≤ C)، فهذا يساعد قليلًا. لكن الحماية الحقيقية تحتاج robust aggregation (مثل median أو trimmed mean). وأيضًا: المصانع المتواطئة ترى noise أقل في الـ DP الموزع.

### س: ماذا لو استخدمنا SGD بدل Adam في FedAvg على Azure؟

**ج (تحليل):** مع SGD، gradient قريب من الصفر يعطي خطوة قريبة من الصفر، فالسحب على مخرج comp3 سيكون أضعف بكثير، وقد يقل فشل FedAvg. لم نختبر هذا. التفسير المبني على Adam مدعوم بالـ logs (الـ validation loss يرتفع بعد الجولة 1).

### س: ماذا لو زدنا μ في FedProx؟

**ج (تحليل):** μ أكبر = الـ models المحلية تبقى أقرب للـ global، فيقل الـ drift لكن يقل أيضًا التعلم المحلي، وفي النهاية يبطؤ التدريب. μ = 0.01 كان كافيًا على Azure. لم نعمل sweep على μ.

### س: ماذا لو كان عند المصنع الجديد labels؟

**ج (تحليل):** يستطيع أن يعمل personalisation (FT) مثل باقي المصانع، وغالبًا سيتحسن أكثر. الآن يستخدم فقط تاريخه غير المعلَّم (للتطبيع) والـ global model والـ global threshold.

### س: ماذا لو شاركنا الـ KG المحلي بين المصانع؟

**ج (تحليل):** خطر على الخصوصية: أعداد الأعطال والـ lifts ونسب الإصلاح معلومات تجارية (ضمان، جودة الموردين). الـ federated KG يحتاج SecAgg أو DP على الأعداد. لذلك نشارك فقط الـ schema والحقائق من الأبحاث.

### س: ماذا لو استخدمنا LLM أكبر؟

**ج (تحليل):** غالبًا شروح أفضل لغويًا، وربما يقل خطأ "اتباع موقع الـ sensor". لكنه أثقل، وقد يحتاج سيرفرًا خارج المصنع، وهذا يخالف هدف بقاء الشرح محليًا. والأهم أن الـ grounding (الـ KG) هو ما أصلح الأفعال، وليس حجم النموذج.

### س: ماذا لو اخترنا أفضل جولة تحت DP؟

**ج (تحليل):** اختيار أفضل جولة من الـ validation losses يكشف معلومات إضافية غير محسوبة في ε. لذلك تحت DP نصدر آخر جولة فقط.

### س: ماذا لو استخدمنا partial participation؟

**ج:** الخيار `client_fraction` موجود في الـ config، لكن **لم ندرسه**. **(تحليل):** مع آلاف المصانع يمكن الاستفادة من subsampling amplification في الـ DP، لكن مع 3 مصانع لا معنى له.

---

## 9. أسئلة صعبة متوقعة من الدكتور

### س: FedAvg يساوي (بل أفضل قليلًا من) الـ centralised على FD004. كيف؟

**ج:** الفرق ليس significant (p = 0.2558)، فنقول parity وليس superiority. الآلية المحتملة هي التطبيع: في الـ federation كل مصنع يطبّع بإحصائياته **الخاصة**، وهذا بالضبط ما يفعله المصنع الجديد. الـ centralised يتعلم على إحصائيات مجمّعة، فمدخلات المصنع الجديد توزيعها مختلف عن تدريبه. أي أن التطبيع لكل مصنع نوع رخيص من الـ domain alignment. وداخل الـ federation، الـ centralised ما زال أفضل أو مساويًا كما هو متوقع.

### س: الـ local-only جيد على اختباره. لماذا الـ federation؟

**ج:** على محركات المصنع نفسه الـ local-only منافس (نفس التوزيع وبيانات كافية). مكسب الـ federation يظهر على **المصنع الجديد**: RMSE ينزل حوالي 6.5 دورة، وAzure held-out PR-AUC يرتفع من حوالي 0.80 إلى 0.99 مع FedProx. والثمن داخل الـ federation في FD003 (الوحيد بعطل الـ fan)، والـ FT يزيل معظمه.

### س: كيف تعرف أن المصانع non-IID؟

**ج:** قسنا، لم نفترض: أعداد مختلفة من ظروف التشغيل وأنواع الأعطال، تصويت sensors مختلف، JS divergence = 1.0 للتقسيم الطبيعي، وcomp3 موجود في مصنع تدريب واحد فقط على Azure. وتجربة Dirichlet تغيّر الـ heterogeneity عمدًا.

### س: لماذا FedProx لا يساعد على C-MAPSS؟

**ج:** مصانع C-MAPSS تختلف في **المدخلات** (ظروف، أنماط أعطال)، والتطبيع لكل ظرف يزيل معظم هذا. ولا تختلف في **مجموعات الـ labels**، وهذا هو الـ drift الذي يستهدفه FedProx. Azure، مع عطل مفقود في مصنعين، هو هذه الحالة بالضبط، وهناك FedProx حاسم.

### س: هل Azure dataset سهل جدًا؟

**ج:** نعم. هو synthetic، وقناة telemetry واحدة لكل مكوّن تقفز قبل العطل. الـ no-skill PR-AUC 0.017، ومع ذلك الـ pooled model يصل 0.997. لذلك المقارنة المهمة **بين** الطرق، وليس المستوى المطلق.

### س: هل الـ SecAgg يبطئ التدريب؟

**ج:** الأقنعة O(m²·d) عمليات integer رخيصة، وهذا لا يُذكر هنا. التواصل مطابق لـ FedAvg العادي: 2 × m × d × 4 bytes لكل جولة.

### س: هل النتائج قابلة للتكرار؟

**ج:** الـ unit tests على CPU وقابلة للتكرار bit-by-bit. التجارب عملت على Apple GPU (MPS) ما عدا Azure DP sweep (CPU)، وكل run يسجل الجهاز. MPS ليس deterministic bit-by-bit، فإعادة التشغيل قد تختلف قليلًا. كل الانحرافات المعروضة عبر الـ seeds. والـ test `tests/test_docs.py` يفشل إذا ذكر RESULTS.md رقمًا غير موجود في الجداول المولّدة.

### س: ما الذي تغيّر عن النسخة القديمة من المشروع؟

**ج:** النسخة القديمة scaffold بـ NumPy (حوالي 400 سطر). المراجعة وجدت: held-out RMSE 90 (أسوأ من الـ constant)، وRMSEs بالملايين بسبب الـ scaler، وFedAvg مطابق للـ centralised (full-batch GD مع خطوة محلية واحدة = نفس الخوارزمية)، وبدون test sets رسمية، وبدون Azure أو privacy أو KG أو LLM. أعدنا كتابة كل شيء.

### س: كيف تمنع الـ LLM من الاختراع؟

**ج:** يرى فقط الدليل والحقائق المستشهد بها، ويُطلب منه نسخ الأفعال حرفيًا، وtemperature 0، والمخرج يُفحص آليًا: الكيانات غير المدعومة، والاستشهادات غير الصالحة، والأفعال خارج الـ KG تُقاس، لا نثق بها.

---

## 10. أرقام يجب حفظها

| الحقيقة | القيمة |
|---|---|
| المصانع | C-MAPSS: FD001/FD002/FD003، المحجوز FD004. Azure: model1/3/4، المحجوز model2 |
| التدريب | 30 جولة × 1 epoch، Adam 1e-3، batch 256، LSTM 2 × 64، 5 seeds (3 للـ sweeps) |
| FD004: FedAvg / local-only / centralised / constant | 17.40 / 23.90 / 18.32 / 43.25 |
| الـ test داخل الـ federation: FedAvg / local-only | 15.13 / 14.52 |
| FD003: FedAvg / local / FedAvg + FT | 17.00 / 14.07 / 14.99 |
| Azure held-out: FedAvg / FedProx / centralised / local | 0.681 / 0.986 / 0.997 / 0.803 |
| بدون per-condition normalisation | 17.14 → 37.51 |
| DP مع 3 مصانع، ε = 10.4 | أسوأ من الـ constant predictor |
| DP مع 12 مصنعًا، σ = 0.3 | 20.64 مقابل 15.37 clip فقط |
| clip فقط | held-out 16.21 (أفضل من 17.40) |
| MIA AUC | local 0.628، centralised 0.589، FedAvg 0.554، FedProx 0.526 |
| الأفعال الصحيحة مع / بدون KG | C-MAPSS 0.90 / 0.00؛ Azure 1.00 / 0.40 |
| التواصل | 40.2 MB (E = 1) → 8.0 MB (E = 5) |
| عدد التشغيلات | 121 run |

---

## 11. القيود والعمل المستقبلي

**القيود:**
1. المصانع محاكاة: C-MAPSS simulator وأجزاؤه ليست شركات؛ Azure synthetic وسهل.
2. مصانع وseeds قليلة: 3 مصانع و5 seeds (3 للـ sweeps). لذلك Holm correction ونذكر حجم الأثر.
3. الـ hyperparameters غير مضبوطة لكل طريقة.
4. الـ DP accounting له افتراضات: مشاركة كاملة، الـ threshold والـ validation loss غير محسوبين، والـ noise الموزع يفترض مصانع honest.
5. SecAgg مبسّط: لا key agreement ولا dropout handling.
6. مقاييس الشرح lexical: تكتشف الكيانات المخترعة والأفعال الخاطئة، لكن ليس سوء الفهم الدقيق (مثل وصف انحراف −3.9σ بأنه "طفيف"). والـ human evaluation لم تُنفذ.
7. MPS ليس deterministic bit-by-bit.

**العمل المستقبلي:**
- record-level DP-SGD داخل كل مصنع.
- SecAgg حقيقي مع key agreement وdropout handling.
- federated KG مع DP على الأعداد.
- GNN على الـ KG كـ predictor.
- تنفيذ الـ human evaluation.
- ضبط الـ hyperparameters لكل طريقة.
- constrained decoding على قائمة أفعال الـ KG.
