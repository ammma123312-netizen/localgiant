# LocalGiant — نموذج ضخم على حاسوبك الشخصي

<div dir="rtl">

**LocalGiant** يشغّل نماذج لغة **أكبر من ذاكرة جهازك** على حاسوب عادي، بسرعة تكفي للاستعمال اليومي، دون أي خادم خارجي
ودون أي خسارة في الجودة. يعمل فوق [llama.cpp](https://github.com/ggml-org/llama.cpp) دون تعديله: يقرأ تخطيط ملف النموذج،
ويقيس جهازك، ويقرر أين يضع كل بايت (بطاقة الرسوميات، الذاكرة، القرص)، ثم يشغّل الخادم بالإعدادات الصحيحة.

> كان المشروع سابقاً **ASA**، وكان يوزّع النموذج على مشغّلات GitHub Actions المجانية. **حُذف ذلك الجزء كله**:
> كل شيء الآن يعمل على جهازك أو على أي خادم تملكه. وكان المستودع مبنياً على تطبيق دردشة اسمه Odysseus دخل بالخطأ، **وحُذف كذلك**. التاريخ محفوظ في [docs/localgiant/HISTORY-ASA.md](docs/localgiant/HISTORY-ASA.md).

📄 **التقرير والقياسات:** [docs/localgiant/REPORT.md](docs/localgiant/REPORT.md) · 🔬 **البحث (مشاريع وأوراق):** [docs/localgiant/RESEARCH.md](docs/localgiant/RESEARCH.md)

## الفكرة في سطرين
سرعة توليد الرمز = البايتات المقروءة لكل رمز ÷ سرعة المكان الذي تُقرأ منه. نماذج **MoE** (مثل Qwen3.6-35B-A3B وDeepSeek)
تقرأ جزءاً صغيراً من أوزانها في كل رمز، فيمكن أن يبقى معظم النموذج على قرص SSD. المطلوب إذن: أن تبقى البايتات **الساخنة**
في الذاكرة، وألا يُقرأ من القرص **بايت واحد لا حاجة له**.

## النتائج المقيسة
Qwen3.6-35B-A3B (Q4_K_M، ملف 20.5 GB) على حاسوب بأربع أنوية ومعالج فقط، دون بطاقة رسوميات. الناتج مطابق حرفياً في كل التجارب.

| الذاكرة المتاحة | الإعداد | رمز/ثانية | قراءة القرص لكل رمز |
|---|---|---|---|
| 8 GB (أقل من نصف النموذج) | llama.cpp الافتراضي | 3.6 | 0.19 GB |
| 8 GB | **LocalGiant دون صلاحيات مدير** (`serve` فقط) | **3.8** | **0.13 GB (−31%)** |
| 8 GB | **LocalGiant** مع صلاحية المدير (sudo) (`tune` + `serve`) | **4.0** | **0.11 GB (−41%)** |
| 6 GB | llama.cpp الافتراضي | 2.6 | 0.32 GB |
| 6 GB | **LocalGiant** | **2.9** | **0.19 GB (−42%)** |
| 8 GB | **ملف أصغر** (خبراء 2 بت من smolmaxxing، 12.3 GB، يخسر قليلاً) | **7.2** | **0.036 GB** |
| 8 GB | **نموذج 80B** (Qwen3-Next-80B، ‏27.6 GB، خبراء 2 بت) | **2.7** | 0.155 GB |

أهم ما تعلمناه (التفاصيل في التقرير):
- **أكبر ربح كان في القراءة المسبقة للقرص.** كل خطأ صفحة يقرأ ما حوله، ومعظمه خبراء لم يطلبها أحد. وllama.cpp نفسه يضاعف
  هذه النافذة بتلميح `POSIX_FADV_SEQUENTIAL`. مكتبة صغيرة (`lg_readahead.so`) يحمّلها `serve` تلقائياً تلغي المضاعفة **دون صلاحيات مدير**
  (−31%)، ومع صلاحية المدير (sudo) يضبط `tune` القرص على 32 KB (−41%).
- **قفل «الخبراء الساخنة» في الذاكرة لم يسرّع شيئاً.** ذاكرة الصفحات في Linux أذكى من أي ترتيب ثابت لأنها تتبع ما استُعمل للتو.
  الأداة موجودة (`--pin`) لكنها ليست الافتراضي، والتقرير يشرح لماذا.
- **المخطط يتوقع السرعة قبل التنزيل:** توقّع 0.186 GB من القرص لكل رمز، والمقيس 0.188.

## أكبر نموذج مقيس بذاكرة 8 GB: ‏80 مليار معامل
`python -m localgiant pull qwen3-next-80b-q2x` ثم `serve` على الجزء الأول. 2.7 رمز/ث بذاكرة 8 GB، أو 3.9 مع `--experts 8` (اختياري ويخسر قليلاً من الجودة: الحيرة +1.3% مقارنةً بالملف نفسه، مقيسة)، على llama.cpp العادي.
الملف من مشروع [smolmaxxing](https://github.com/hyperionaidev/smolmaxxing) (خبراء 2 بت: يخسر قليلاً من الجودة، التفاصيل في التقرير، القسم ط).
ولـ 35B بسرعة المحادثة: `pull qwen3.6-35b-q2x` (7.2 رمز/ث بذاكرة 8 GB).

## نماذج 200 مليار معامل فأكثر
- **بذاكرة 8 GB: لا** (أقل من 0.7 رمز/ث مع أي برنامج منشور). الجزء الذي يُقرأ مع كل كلمة وحده أكبر من 6 GB.
- **بذاكرة 16 GB وقرص NVMe سريع: نعم لكن ببطء، نحو 1 رمز/ث** (Qwen3.5-397B، MiMo-V2.6-Flash). يصلح للمهام الطويلة لا للمحادثة.
- **الأسرع للمحادثة بذاكرة قليلة:** نماذج كبيرة بخبراء صغيرة، مثل Qwen3.5-122B أو Qwen3.8-Flash-Next (~160B): نحو 2 رمز/ث بذاكرة 16 GB.
- **`--experts 6` (اختياري، يخسر قليلاً):** +28% سرعة مقابل +5% حيرة، مقيس. الأرقام والأسباب في [التقرير](docs/localgiant/REPORT.md) (القسمان ز وح).
- قبل شراء أي قطعة: `python -m localgiant pick --ram-gb 16 --disk-gbs 3` يقدّر السرعة لكل نموذج بقرص بتلك السرعة.

## التشغيل
```bash
# 1) ثبّت LocalGiant (لا يحتاج أي مكتبة) وابنِ llama.cpp (يكتشف CUDA أو ROCm أو Metal أو Vulkan)
pip install .            # أو شغّل الأوامر من المجلد مباشرة: python -m localgiant ...
scripts/localgiant/install.sh

# 2) اختر نموذجاً يناسب جهازك ونزّله
python -m localgiant pick                      # يرتّب النماذج لجهازك من ترويسات ملفاتها (دون تنزيلها)
python -m localgiant pull qwen3.6-35b          # ينزّل إلى ~/models مع الاستئناف إن انقطع

# 3) شغّله
python -m localgiant serve ~/models/Qwen3.6-35B-A3B-Q4_K_M.gguf   # http://127.0.0.1:8080/v1
sudo python -m localgiant tune ~/models/Qwen3.6-35B-A3B-Q4_K_M.gguf --apply   # اختياري، يحتاج صلاحية المدير (sudo): +5% أخرى
```
افتح http://127.0.0.1:8080 للمحادثة من المتصفح (واجهة llama-server)، أو استعمل أي عميل متوافق مع OpenAI.

**نموذجان معاً (اختياري):** شغّل نموذجاً صغيراً سريعاً بـ llama-server على المنفذ 8001، ثم `localgiant/router/serve.sh`.
تحصل على نقطة اتصال واحدة (`http://127.0.0.1:4000/v1`) فيها `lg-big` و`lg-fast`، ومع `LG_ROUTER_AUTO=1` نموذج `lg-auto`
الذي يرسل الأسئلة القصيرة البسيطة إلى الصغير وكل ما يحتاج تفكيراً إلى الكبير.

| الأمر | الوظيفة |
|---|---|
| `pick` | يرتّب كتالوج النماذج لجهازك: يقرأ ترويسة كل ملف عبر HTTP (بضعة MB) ويشغّل المخطط الحقيقي عليها. `--disk-gbs` لتجربة قرص آخر |
| `pull` | ينزّل نموذجاً من الكتالوج أو أي ملف GGUF من Hugging Face، مع الاستئناف والتحقق من الحجم |
| `plan` | يقرأ الملف ويقيس الجهاز، ثم يوزّع البايتات ويقدّر السرعة ويطبع أمر llama.cpp |
| `serve` | `plan` ثم تشغيل الخادم، مع مكتبة القراءة المسبقة تلقائياً (`--dry-run` للطباعة فقط، `--pin dense/hot` للقفل الاختياري) |
| `serve --mtp` | اختياري: فك ترميز تخميني برأس MTP (`pull qwen3.6-35b-mtp-head`). +47% في الكود حين يتسع النموذج للذاكرة، ولا يفيد في النثر أو مع البث من القرص |
| `serve --experts N` | **يخسر جودة، اختياري:** عدد أقل من الخبراء لكل كلمة. 6 من 8: +28% سرعة و+5% حيرة (مقيس) |
| `tune` | يعرض أو يضبط القراءة المسبقة للقرص الذي يحمل النموذج |
| `inspect` | حجم الجزء الكثيف والخبراء وذاكرة السياق لكل رمز |
| `hotness` | توزيع استعمال الخبراء من ملف imatrix |
| `pin` / `status` | مدير الإقامة: قفل نطاقات في الذاكرة، وعرض ما هو مقيم الآن |
| `hw` | الذاكرة وعرض نطاق الذاكرة والقرص وبطاقات الرسوميات |
| `estimate` | تقدير نماذج لم تنزّلها بعد (`--list`) |
| `bench` | تجارب قابلة للتكرار بحدود ذاكرة حقيقية (cgroup) ومقارنة النص الناتج |

## الكود
| الملف | الوظيفة |
|---|---|
| `localgiant/gguf.py` | قارئ GGUF بلغة Python فقط: موضع كل موتر **وكل خبير** داخل الموترات المدمجة |
| `localgiant/plan.py` | المخطط: VRAM ← الكثيف وذاكرة السياق والطبقات الأخيرة، الذاكرة ← الباقي، ونموذج إصابة LRU مقيس |
| `localgiant/residency.py` | مدير الإقامة (`mlock` لنطاقات البايتات في ذاكرة الصفحات المشتركة، و`mincore` للعرض) |
| `localgiant/tune.py` | ضبط القراءة المسبقة (يحتاج صلاحية المدير) |
| `localgiant/native/lg_readahead.c` | مكتبة `LD_PRELOAD` تلغي مضاعفة القراءة المسبقة لملفات النموذج، تُبنى تلقائياً بمترجم النظام |
| `localgiant/models.py` | `pick` و`pull`: كتالوج نماذج حقيقية، وقراءة ترويسات عن بُعد، وتنزيل مع الاستئناف |
| `localgiant/bench.py` | تجارب cgroup، وقراءات القرص من `/proc/pid/io`، والتحقق من تطابق النص |
| `localgiant/router/` | نقطة اتصال واحدة متوافقة مع OpenAI (LiteLLM) مع توجيه تلقائي بين نموذج سريع ونموذج كبير |
| `localgiant/projects.yaml` | 133 مشروعاً مفتوح المصدر مصنّفة حسب أثرها على الجودة |

## حدود صريحة
- النماذج الكثيفة (غير MoE) الأكبر من الذاكرة تبقى بطيئة: كل رمز يقرأ النموذج كله. LocalGiant يفيد مع MoE.
- معالجة الطلب الطويل تلمس معظم الخبراء، فأول رد بعد طلب طويل يأخذ ثواني إضافية حين يكون النموذج أكبر من الذاكرة.
- **«النص متطابق» يخص توزيعاً ثابتاً.** نقل خبراء بين المعالج وبطاقة الرسوميات قد يغيّر النص قليلاً في llama.cpp لاختلاف
  التقريب الحسابي (ورقة IsoMoE). الجودة لا تنخفض، لكن النص قد لا يطابق التشغيل على المعالج وحده بتاً ببت.
- **التخمين (`--mtp`) يغيّر النص حرفياً** في llama.cpp ويبطئ مع البث من القرص، لذلك ليس افتراضياً.
- طُوّر واختُبر على Linux. `tune` يحتاج صلاحية المدير (sudo)، وكل ما عداه يعمل بحساب عادي. على macOS وWindows يعمل `plan` و`inspect` و`estimate`، وبقية الأوامر لم تُختبر هناك.

</div>

**English summary.** LocalGiant runs language models that are larger than your RAM on an ordinary PC, with no
hosted service and no quality loss, on top of an unmodified llama.cpp. It reads the GGUF layout (down to each
expert inside fused MoE tensors), probes the machine, places bytes across VRAM / RAM / SSD and launches
`llama-server`. `pick` ranks real models for your machine from their remote GGUF headers before you download
anything. Measured on Qwen3.6-35B-A3B (20.5 GB) with 8 GB of RAM, CPU only: 3.8 tok/s without root, 4.0 with
root, identical output. The biggest win is read-ahead: llama.cpp's POSIX_FADV_SEQUENTIAL doubles it, and a
tiny LD_PRELOAD shim that undoes this cuts disk reads per token by 31% (−41% with the drive at 32 KB); statically pinning
"hot" experts did *not* beat Linux's LRU page cache, and the report explains why. 200B+ models need about 16 GB and a fast NVMe for ~1 tok/s; 8 GB is not enough for them
(their always-read dense part alone is 6+ GB). Measured with 8 GB on stock llama.cpp: an 80B MoE (Qwen3-Next-80B, 2-bit
experts from smolmaxxing) at 2.7 tok/s (3.9 with opt-in, lossy `--experts 8`: perplexity +1.3% vs the same file), and Qwen3.6-35B with that file mix at 7.2 tok/s (lossy: KLD 0.18). `serve --experts 6` is an opt-in, lossy +28% (perplexity +5%, measured). The former ASA swarm that ran
on free GitHub Actions runners has been removed. Report: [docs/localgiant/REPORT.md](docs/localgiant/REPORT.md).
