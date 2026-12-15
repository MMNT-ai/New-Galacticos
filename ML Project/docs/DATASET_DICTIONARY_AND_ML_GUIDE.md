# 📘 قاموس البيانات ودليل بناء نماذج التعلم الآلي
## (Football Scouting & Analytics Pipeline Data Dictionary & ML Blueprint)

---

## 📌 جدول المحتويات
1. [نظرة عامة على البيانات](#-نظرة-عامة-على-البيانات)
2. [القاموس الشامل للأعمدة (249 عموداً مقسمة حسب الفئة)](#-القاموس-الشامل-للأعمدة)
   - [1. المعرفات والبيانات الشخصية (Metadata & Profile)](#1-المعرفات-والبيانات-الشخصية-metadata--profile)
   - [2. الإحصائيات التراكمية ودقائق اللعب (Raw Counting Stats)](#2-الإحصائيات-التراكمية-ودقائق-اللعب-raw-counting-stats)
   - [3. المقاييس البيومترية ومراحل العمر (Physical & Age Curves)](#3-المقاييس-البيومترية-ومراحل-العمر-physical--age-curves)
   - [4. معدلات الـ 90 دقيقة والمعدلة إحصائياً (Per-90 & Bayesian Adjusted)](#4-معدلات-الـ-90-دقيقة-والمعدلة-إحصائيا-per-90--bayesian-adjusted)
   - [5. نسب الكفاءة والتحويل (Efficiency & Conversion Ratios)](#5-نسب-الكفاءة-والتحويل-efficiency--conversion-ratios)
   - [6. نمط اللعب وتوزيع القرارات التكتيكية (Action Shares & Style)](#6-نمط-اللعب-وتوزيع-القرارات-التكتيكية-action-shares--style)
   - [7. المقاييس المعيارية داخل المركز (Z-Scores & Percentiles)](#7-المقاييس-المعيارية-داخل-المركز-z-scores--percentiles)
   - [8. درجات الانتماء للأدوار التكتيكية (12 Tactical Archetypes)](#8-درجات-الانتماء-للأدوار-التكتيكية-12-tactical-archetypes)
   - [9. مؤشرات الاسكاوتنج وسياق الفريق (Team Context & Carry)](#9-مؤشرات-الاسكاوتنج-وسياق-الفريق-team-context--carry)
3. [دليل بناء نماذج التعلم الآلي (Features vs Target)](#-دليل-بناء-نماذج-التعلم-الآلي-features-vs-target)
   - [السيناريو 1: التنبؤ بمؤشر الأداء الكشفي (Regression)](#-السيناريو-1-التنبؤ-بمؤشر-الأداء-الكشفي-scouting-performance-regression)
   - [السيناريو 2: تصنيف الأدوار التكتيكية (Multi-Class Classification)](#-السيناريو-2-تصنيف-الأدوار-التكتيكية-tactical-role-classification)
   - [السيناريو 3: اكتشاف المواهب الشابة المتفجرة (Wonderkid Classification)](#-السيناريو-3-اكتشاف-المواهب-الشابة-المتفجرة-wonderkid-detector)
   - [السيناريو 4: التنبؤ بالقيمة السوقية (Market Value Estimation)](#-السيناريو-4-التنبؤ-بالقيمة-السوقية-market-value-estimation)
   - [أعمدة يُحظر استخدامها في التدريب (Data Leakage)](#-أعمدة-يُحظر-استخدامها-في-التدريب-data-leakage)
4. [كود بايثون نموذجي لبدء التدريب (Python Starter Template)](#-كود-بايثون-نموذجي-لبدء-التدريب)

---

## 🌐 نظرة عامة على البيانات
تم استخراج هذه البيانات عبر **API-Football** وتمت معالجتها وهندستها لتشمل أكثر من **34 دوري وبطولة عالمية**.
تحتوي قاعدة البيانات الموحدة `data/master_scouting/master_players_season_unique.csv` على:
- **1,658 لاعب فريد**.
- **249 عموداً ومؤشراً إحصائياً وتكتيكياً وبيومترياً**.
- تطبيق خوارزميات إحصائية متقدمة مثل **Empirical Bayes Shrinkage** و **Within-Position Normalization**.

---

## 📚 القاموس الشامل للأعمدة

### 1. المعرفات والبيانات الشخصية (Metadata & Profile)
تُستخدم للتعريف باللاعب وتصفية النتائج جغرافياً أو عمرياً:
| العمود | الوصف والهدف منه |
|---|---|
| `player_id` | المعرف الرقمي الفريد للاعب في قاعدة البيانات. |
| `player_name` | الاسم الرياضي المشهور للاعب (مثل L. Messi). |
| `player_firstname`, `player_lastname` | الاسم الأول والاسم الأخير للاعب. |
| `player_age` | عمر اللاعب كعدد صحيح. |
| `birth_date`, `birth_place`, `birth_country` | تاريخ ومكان ودولة ميلاد اللاعب. |
| `nationality` | جنسية اللاعب الرياضية. |
| `height`, `weight` | الطول والوزن بالنص الأصلي (مثل 185 cm و 80 kg). |
| `injured` | هل اللاعب مصاب حالياً (True/False). |
| `photo` | رابط الصورة الشخصية للاعب على سيرفرات API-Football. |
| `league_id`, `league_name`, `league_name_clean` | رقم واسم الدوري (مثل Premier League, La Liga). |
| `league_country`, `league_logo`, `league_flag` | دولة الدوري وشعاره وعلم الدولة. |
| `team_ids`, `teams_played` | الأندية التي لعب لها خلال الموسم (مهمة لمن انتقل في يناير). |
| `team_count` | عدد الأندية التي مثلها في الموسم الواحد. |
| `primary_position` | المركز المسجل للاعب في الملعب (Attacker, Midfielder, Defender, Goalkeeper). |
| `primary_team_id`, `primary_team_name` | النادي الأكثر مشاركة معه خلال الموسم. |
| `games_captain` | هل ارتدى شارة القيادة خلال الموسم (مؤشر شخصية وقيادة). |

---

### 2. الإحصائيات التراكمية ودقائق اللعب (Raw Counting Stats)
الأرقام الخام الإجمالية على مدار الموسم:
| العمود | الوصف والهدف منه |
|---|---|
| `games_appearences` | عدد المباريات الإجمالي التي شارك فيها. |
| `games_lineups` | عدد المباريات التي بدأها كأساسي. |
| `games_minutes` | إجمالي دقائق اللعب (المعيار الأساسي لثقة العينة). |
| `substitutes_in`, `substitutes_out`, `substitutes_bench` | مرات الدخول كبديل، الخروج كبديل، والجلوس على الدكة. |
| `goals_total` | إجمالي الأهداف المسجلة (بما فيها ركلات الجزاء). |
| `non_penalty_goals` | الأهداف بدون ركلات الجزاء (أهم إحصائياً لتقييم المهاجم). |
| `goals_assists` | التمريرات الحاسمة المباشرة. |
| `goal_contributions` | إجمالي المساهمات التهديفية (أهداف + أسيست). |
| `non_penalty_goal_contributions` | المساهمات التهديفية دون ركلات الجزاء. |
| `shots_total`, `shots_on` | إجمالي التسديدات، والتسديدات الموجهة بين القائمين والعارضة. |
| `passes_total`, `passes_key` | إجمالي التمريرات، والتمريرات التي صنعت فرصة تسديد مباشرة. |
| `passes_accuracy` | نسبة دقة التمرير كما وردت من المصدر. |
| `tackles_total` | التدخلات الدفاعية (التاكلينج) الناجحة. |
| `tackles_blocks` | التصدي للتسديدات والعرضيات كحائط صد. |
| `tackles_interceptions` | اعتراض التمريرات وقطع خطوط التمرير. |
| `defensive_actions_total` | مجموع الأفعال الدفاعية (تاكلز + بلوك + اعتراض). |
| `duels_total`, `duels_won` | إجمالي الصراعات الثنائية (أرضية وهوائية) والصراعات المكتسبة. |
| `dribbles_attempts`, `dribbles_success`, `dribbles_past` | محاولات المراوغة، المراوغات المكتملة، وتجاوز الخصوم. |
| `fouls_drawn`, `fouls_committed` | الأخطاء المكتسبة (المحصلة)، والأخطاء المرتكبة ضد الخصم. |
| `cards_yellow`, `cards_yellowred`, `cards_red` | البطاقات الصفراء، الطرد بإنذارين، والطرد المباشر. |
| `penalty_scored`, `penalty_missed`, `penalty_won`, `penalty_commited` | إحصائيات ركلات الجزاء المنفذة والمكتسبة والمرتكبة. |
| `goals_saves`, `goals_conceded` | تصديات حارس المرمى، والأهداف التي دخلت مرماه. |
| `games_rating` | متوسط تقييم اللاعب في المباريات (من 10). |

---

### 3. المقاييس البيومترية ومراحل العمر (Physical & Age Curves)
تُحدد تكوين الجسم وقوة البنية ومرحلة المسيرة الاحترافية:
| العمود | الوصف والهدف منه |
|---|---|
| `height_cm` | الطول بالسنتيمتر كرقم حقيقي دقيق (تم تنظيفه ومعالجته). |
| `weight_kg` | الوزن بالكيلوغرام كرقم حقيقي. |
| `bmi_proxy` | مؤشر كتلة الجسم (الوزن ÷ مربع الطول بالمتر). |
| `age_exact` | العمر الدقيق باليوم نسبةً لبداية الموسم الكروي. |
| `age_prime_delta` | المسافة عن سن الذروة (عمر 26.5 سنة). القيمة السالبة تعني لاعب شاب لم يصل لقمته بعد. |
| `age_market_multiplier` | مُعامل العمر السوقي (يمنح وزناً أعلى للاعبين بعمر 21-25 سنة). |
| `career_stage` | مرحلة المسيرة: `U21_Prospect`, `Developing_21_23`, `Peak_Prime_24_28`, `Experienced_29_32`, `Veteran_32_Plus`. |
| `physical_frame_type` | النمط الجسدي: `Tall_Power_Frame` (طويل وبدني)، `Compact_Agile_Frame` (قصير ومرن وسريع)، إلخ. |

---

### 4. معدلات الـ 90 دقيقة والمعدلة إحصائياً (Per-90 & Bayesian Adjusted)
> [!NOTE]
> **لماذا نحتاج `_adj_per90`؟**
> عند قسمة الأرقام على الدقائق فقط (`_per90`)، فإن لاعباً لعب 15 دقيقة وسجل هدفاً سيبدو بمعدل خارق (6 أهداف لكل 90 دقيقة)!
> لحل هذه المعضلة تم تطبيق **Empirical Bayes Shrinkage**:
> $$w = \frac{\text{minutes}}{\text{minutes} + \text{min\_minutes}}$$
> اللاعب قليل الدقائق يتم سحب معدله نحو متوسط مركزه حتى تتجمع عينة دقائق كافية لتأكيد مستواه.

| العمود الأساسي | النسخة المعدلة بايزياً (`_adj_per90`) | الوصف |
|---|---|---|
| `goals_total_per90` | `goals_total_adj_per90` | معدل التهديف الإجمالي لكل 90 دقيقة. |
| `non_penalty_goals_per90` | `non_penalty_goals_adj_per90` | الأهداف بدون ركلات الجزاء لكل 90 دقيقة. |
| `goals_assists_per90` | `goals_assists_adj_per90` | صناعة الأهداف لكل 90 دقيقة. |
| `shots_total_per90` | `shots_total_adj_per90` | حجم وكثافة التسديد لكل 90 دقيقة. |
| `shots_on_per90` | `shots_on_adj_per90` | التسديدات الخطيرة الموجهة للمرمى لكل 90 دقيقة. |
| `passes_total_per90` | `passes_total_adj_per90` | حجم التمرير وطلب الكرة في المباراة. |
| `passes_key_per90` | `passes_key_adj_per90` | صناعة الفرص المحققة لكل 90 دقيقة. |
| `tackles_total_per90` | `tackles_total_adj_per90` | معدل التدخلات الأرضية الناجحة. |
| `tackles_interceptions_per90`| `tackles_interceptions_adj_per90`| معدل قراءة اللعب واعتراض الكرة. |
| `duels_won_per90` | `duels_won_adj_per90` | الصراعات الفردية المكتسبة لكل 90 دقيقة. |
| `dribbles_success_per90` | `dribbles_success_adj_per90` | المراوغات الناجحة وكسر الخطوط. |
| `fouls_drawn_per90` | `fouls_drawn_adj_per90` | كسب الأخطاء والفاولات لكل 90 دقيقة. |

---

### 5. نسب الكفاءة والتحويل (Efficiency & Conversion Ratios)
تقيس جودة القرار وليس فقط كمية المحاولات:
| العمود | المعادلة والهدف |
|---|---|
| `goal_conversion_pct` | نسبة تحويل التسديدات إلى أهداف (أهداف ÷ تسديدات × 100). |
| `shot_on_target_pct` | دقة التسديد (تسديدات في المرمى ÷ إجمالي التسديدات × 100). |
| `non_penalty_conversion_pct`| كفاءة الإنهاء باللعب المفتوح (استبعاد ضربات الجزاء). |
| `duel_win_pct` | نسبة الفوز بالصراعات الثنائية المباشرة (الالتحامات). |
| `dribble_success_pct` | نسبة نجاح المراوغات (مراوغات ناجحة ÷ محاولات × 100). |
| `pass_accuracy_pct` | دقة التمرير المرجحة بحجم التمرير والدقائق. |
| `gk_save_pct_proxy` | نسبة تصديات الحارس من مجمل الكرات الموجهة لمرماه. |
| `start_rate_pct` | نسبة مشاركة اللاعب كعنصر أساسي في التشكيل. |
| `minutes_per_appearance` | متوسط الدقائق الملعوبة في كل ظهور (أساسي أم بديل متأخر). |

---

### 6. نمط اللعب وتوزيع القرارات التكتيكية (Action Shares & Style)
تُحلل سلوك اللاعب عند امتلاك الكرة، وتفصل بين أساليب اللعب:
| العمود | الوصف والهدف التكتيكي |
|---|---|
| `on_ball_involvement_per90` | حجم التدخل في سير المباراة بلمس الكرة لكل 90 دقيقة. |
| `passing_volume_share_pct` | نسبة اتخاذ قرار التمرير من مجمل تصرفات اللاعب بالكرة. |
| `shooting_volume_share_pct` | نسبة اتخاذ قرار التسديد عند استلام الكرة. |
| `dribbling_volume_share_pct`| نسبة اتخاذ قرار المراوغة الفردية. |
| `defensive_volume_share_pct`| نسبة انخراطه في المهام الدفاعية والضغط. |
| `playmaking_to_shooting_ratio` | النسبة بين صناعة الفرص والتسديد (مرتفعة عند صانعي اللعب وكين، ومنخفضة عند هالاند). |
| `key_pass_per_100_passes` | عدد الفرص المصنوعة لكل 100 تمريرة (يقيس الخطورة والعمق). |
| `ball_retention_under_pressure_proxy` | القدرة على حماية الكرة تحت الضغط (المراوغات + الأخطاء المكتسبة). |
| `defensive_duel_intensity_per90` | كثافة الالتحامات الدفاعية وطلب الكرة من الخصم. |

---

### 7. المقاييس المعيارية داخل المركز (Z-Scores & Percentiles)
- **`_z_pos` (Within-Position Z-Score)**: الفارق المعياري للاعب عن متوسط لاعبي مركزه فقط (من -3.5 إلى +3.5).
- **`_pct_pos` (Position Percentile)**: الترتيب المئوي (0 إلى 100%) للاعب وسط أقرانه في نفس المركز.

> **أمثلة هامة:**
> - `non_penalty_goals_adj_per90_z_pos`
> - `passes_key_adj_per90_pct_pos`
> - `pass_accuracy_pct_z_pos`
> - `tackles_total_adj_per90_pct_pos`
> - `duels_won_adj_per90_z_pos`

---

### 8. درجات الانتماء للأدوار التكتيكية (12 Tactical Archetypes)
درجات من **0 إلى 100** تمثل مدى تطابق مهارات اللاعب مع الأدوار التكتيكية الحديثة:
| العمود | الدور التكتيكي | أمثلة للاعبين |
|---|---|---|
| `role_poacher_finisher_score` | قناص صندوق / هداف مباشر | إرلينغ هالاند، ليفاندوفسكي |
| `role_deep_lying_forward_score` | مهاجم ساقط ومحطة صناعة | هاري كين، كريم بنزيما، ميسي |
| `role_target_man_score` | مهاجم محطة هوائي وبدني | أوليفييه جيرو، توماس خوري |
| `role_wide_forward_dribbler_score`| جناح هداف ومخترق بالمراوغة | محمد صلاح، فينيسيوس جونيور |
| `role_advanced_playmaker_score` | صانع ألعاب متقدم (رقم 10) | كيفين دي بروين، برونو فيرنانديز |
| `role_deep_lying_playmaker_score` | ريجيستا وموزع لعب متأخر | توني كروس، رودري، فيراتي |
| `role_box_to_box_midfielder_score`| لاعب وسط شامل بدني وهجومي | جود بيلينجهام، فيدي فالفيردي |
| `role_ball_winning_destroyer_score`| قاطع كرات دفاعي صريح (رقم 6)| جواو بالينيا، نغولو كانتي |
| `role_ball_playing_defender_score` | مدافع قلب بناء لعب وتمرير | فيرجيل فان دايك، ويليام ساليبا |
| `role_attacking_fullback_score` | ظهير هجومي وصانع عرضيات | جواو كانسيلو، ترينت أرنولد |
| `role_stopper_defender_score` | قلب دفاع كلاسيكي والتحامات | بريمر، تاركوفسكي |
| `role_shot_stopper_gk_score` | حارس تصديات ورد فعل سريع | يان أوبلاك، مارفيل هيتز |
| `primary_tactical_role` | الدور الأساسي الأعلى تصنيفاً للاعب. |
| `secondary_tactical_role` | الدور الثانوي البديل. |
| `is_hybrid_tactical_profile` | هل اللاعب يجمع بين دورين بفارق أقل من 5 نقاط؟ |

---

### 9. مؤشرات الاسكاوتنج وسياق الفريق (Team Context & Carry)
توضح هل اللاعب نجم يحمل فريقه على عاتقه أم لاعب عادي في منظومة قوية:
| العمود | الوصف والهدف منه |
|---|---|
| `team_goals_share_pct` | نسبة أهداف اللاعب من إجمالي أهداف فريقه كاملاً. |
| `team_shots_share_pct` | نسبة تسديداته من إجمالي تسديدات فريقه. |
| `team_key_passes_share_pct`| نسبة صناعته للفرص من مجمل صناعة فريقه. |
| `rating_above_team_avg` | فارق تقييمه الشخصي عن متوسط تقييم باقي زملائه بالفريق (إيجابي = نجم بارز). |
| `scouting_performance_index` | المؤشر الكشفي الشامل للأداء الفني والتكتيكي (0 إلى 100). |
| `estimated_scouting_value_index` | القيمة الكشفية التقديرية (تدمج الأداء الفني مع عامل السن والنمو). |
| `market_value_eur` | القيمة السوقية باليورو (إذا توفرت بيانات ترانسفير ماركت). |
| `value_for_money_score` | كفاءة السعر مقابل الأداء الكروي (الأداء ÷ القيمة). |

---

## 🎯 دليل بناء نماذج التعلم الآلي (Features vs Target)

### 📌 السيناريو 1: التنبؤ بمؤشر الأداء الكشفي (Scouting Performance Regression)
* **نوع المسألة**: Regression (انحدار توقعي).
* **الهدف المطلوب التنبؤ به (Target $y$)**:
  - `scouting_performance_index` أو `games_rating`.
* **المدخلات المقترحة (Features $X$)**:
  - `non_penalty_goals_adj_per90`
  - `goals_assists_adj_per90`
  - `passes_key_adj_per90`
  - `pass_accuracy_pct`
  - `dribbles_success_adj_per90`
  - `duel_win_pct`
  - `tackles_total_adj_per90`
  - `playmaking_to_shooting_ratio`
  - `team_goals_share_pct`
  - `age_exact`, `bmi_proxy`, `height_cm`

---

### 📌 السيناريو 2: تصنيف الأدوار التكتيكية (Tactical Role Classification)
* **نوع المسألة**: Multi-Class Classification (تصنيف متعدد الفئات).
* **الهدف المطلوب التنبؤ به (Target $y$)**:
  - `primary_tactical_role` (مثل Poacher, Regista, Ball-Playing Defender...).
* **المدخلات المقترحة (Features $X$)**:
  - مقاييس توزيع القرارات: `passing_volume_share_pct`, `shooting_volume_share_pct`, `dribbling_volume_share_pct`, `defensive_volume_share_pct`
  - نسب الكفاءة: `playmaking_to_shooting_ratio`, `goal_conversion_pct`, `shot_on_target_pct`, `duel_win_pct`
  - معدلات اللعب: `passes_total_adj_per90`, `passes_key_adj_per90`, `dribbles_success_adj_per90`, `tackles_interceptions_adj_per90`
  - البنية البدنية: `height_cm`, `weight_kg`, `bmi_proxy`

---

### 📌 السيناريو 3: اكتشاف المواهب الشابة المتفجرة (Wonderkid Detector)
* **نوع المسألة**: Binary Classification (1 = موهبة مستقبلية خارقة، 0 = لاعب عادي).
* **الهدف المطلوب التنبؤ به (Target $y$)**:
  - يتم اشتقاق عمود ثنائي:
    ```python
    y = ((df["player_age"] <= 21) & (df["scouting_performance_index"] >= 65.0)).astype(int)
    ```
* **المدخلات المقترحة (Features $X$)**:
  - `on_ball_involvement_per90`
  - `ball_retention_under_pressure_proxy`
  - `passes_key_per90`, `dribbles_success_adj_per90`
  - `rating_above_team_avg`
  - `sample_confidence_weight`
  - `physical_frame_type` (عبر One-Hot Encoding)

---

### 📌 السيناريو 4: التنبؤ بالقيمة السوقية (Market Value Estimation)
* **نوع المسألة**: Regression (توقع سعر الانتقال باليورو).
* **الهدف المطلوب التنبؤ به (Target $y$)**:
  - `estimated_scouting_value_index` أو `market_value_eur`.
* **المدخلات المقترحة (Features $X$)**:
  - `age_exact`, `age_market_multiplier`, `age_prime_delta`
  - `scouting_performance_index`
  - `primary_role_score`
  - `league_id` (الدوري الذي يلعب فيه يؤثر بشدة على القيمة التسويقية)
  - `non_penalty_goals_adj_per90`, `goals_assists_adj_per90`

---

### ⚠️ أعمدة يُحظر استخدامها في التدريب (Data Leakage)
1. **معرفات وأسماء وروابط لا علاقة لها بالمهارة**:
   `player_id`, `player_name`, `player_firstname`, `player_lastname`, `photo`, `birth_date`, `birth_place`.
2. **الأعمدة الناتجة مباشرة من الـ Target**:
   - لو كان الـ Target هو `primary_tactical_role`، **لا تستخدم** أعمدة `role_*_score` لأنها مشتقة منها وتؤدي لتسريب البيانات (Data Leakage).
   - لو كان الـ Target هو `estimated_scouting_value_index`، **لا تستخدم** `scouting_performance_index` أو `age_market_multiplier` لنفس السبب.

---

## 💻 كود بايثون نموذجي لبدء التدريب

```python
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

# 1. تحميل قاعدة البيانات المجمعة
df = pd.read_csv("data/master_scouting/master_players_season_unique.csv")

# 2. فلترة اللاعبين ذوي العينة الموثوقة (لعبوا أكثر من 450 دقيقة)
df_clean = df[df["is_reliable_sample"] == True].copy()

# 3. تحديد الـ Features والـ Target
features = [
    "non_penalty_goals_adj_per90",
    "goals_assists_adj_per90",
    "passes_key_adj_per90",
    "pass_accuracy_pct",
    "dribbles_success_adj_per90",
    "tackles_total_adj_per90",
    "duel_win_pct",
    "playmaking_to_shooting_ratio",
    "team_goals_share_pct",
    "age_exact",
    "height_cm",
    "bmi_proxy",
]

target = "scouting_performance_index"

# 4. تجهيز المصفوفات والتعامل مع القيم المفقودة
X = df_clean[features].fillna(0.0)
y = df_clean[target]

# 5. تقسيم البيانات
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 6. تدريب الموديل
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 7. التقييم
preds = model.predict(X_test)
print(f"R² Score: {r2_score(y_test, preds):.3f}")
print(f"RMSE: {mean_squared_error(y_test, preds, squared=False):.3f}")
```
