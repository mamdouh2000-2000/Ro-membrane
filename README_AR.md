# مشروع مراقبة RO Membrane — Raspberry Pi 4

## خريطة التوصيل الحالية

| الوظيفة | BCM GPIO | رقم الرجل الفعلي Physical Pin |
|---|---:|---:|
| DS18B20 DATA | 4 | 7 |
| ADS1115 SDA | 2 | 3 |
| ADS1115 SCL | 3 | 5 |
| Flow Signal | 24 | 18 |
| Float Switch | 25 | 22 |
| Relay CH1 | 5 | 29 |
| Relay CH2 | 6 | 31 |
| Relay CH3 | 13 | 33 |
| Relay CH4 | 19 | 35 |

خريطة الـFlow على Physical Pin 18 مؤكدة من آخر توصيل ذكره المستخدم. الـFloat مضبوط افتراضيًا على Physical Pin 22 حسب التوزيع السابق؛ لو موصل في رجل مختلفة، غيّر رقم BCM في أمر التشغيل باستخدام `--float-gpio`.

## 1) تجهيز النظام

```bash
sudo apt update
sudo apt install -y python3-venv python3-gpiozero python3-lgpio i2c-tools
cd ~/RO_MEMBRANE_AI
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

فعّل I2C و1-Wire من:

```bash
sudo raspi-config
```

ثم Interface Options، وفعّل I2C و1-Wire، وبعدها أعد التشغيل.

## 2) التأكد من DS18B20

```bash
ls /sys/bus/w1/devices/
cat /sys/bus/w1/devices/28-*/w1_slave
```

ظهور مجلد يبدأ بـ `28-` يعني أن النظام اكتشف الحساس. القراءة التي تنتهي بـ `crc=... YES` سليمة من ناحية فحص CRC. قيمة `t=33375` تعني 33.375 درجة مئوية.

## 3) تسجيل بيانات الحساسات

شغّل من داخل مجلد المشروع:

```bash
cd ~/RO_MEMBRANE_AI
sudo .venv/bin/python ro_hardware_test.py --csv data/normal_baseline.csv
```

أوقف التسجيل باستخدام Ctrl+C. يتم تسجيل صف كل ثانية في ملف CSV.

البرنامج يسجل:
- خرج ADS1115 من A0 وA1 بالفولت، وليس ppm.
- درجة حرارة DS18B20.
- نبضات Flow وترددها ومعدل تدفق تقديري.
- حالة تلامس Float Switch (OPEN/CLOSED).

للتغيير اليدوي لأرقام GPIO:

```bash
sudo .venv/bin/python ro_hardware_test.py --flow-gpio 24 --float-gpio 25 --csv data/normal_baseline.csv
```

الأرقام في `--flow-gpio` و`--float-gpio` هي BCM GPIO وليست أرقام الأرجل الفعلية.

## 4) ملاحظات المعايرة

- قراءات TDS الحالية فولت فقط. لا تحولها إلى ppm ولا تقارنها بحد 300 ppm قبل معايرة لوحتي TDS بمحاليل مرجعية معروفة والتحقق من معادلة التحويل.
- YF-S201 يستخدم في الكود تقديرًا مبدئيًا: L/min = Hz / 7.5. يجب معايرته بقياس حجم مياه معروف والزمن.
- صفر Flow طبيعي إذا لم تمر مياه داخل الحساس.
- Float يسجل حالة المفتاح الكهربائية فقط. حدد عمليًا هل OPEN أو CLOSED تعني مستوى خزان مرتفع قبل استخدامه للتحكم.

## 5) تدريب نموذج الحالة الطبيعية

لا تدرب الموديل على اختبار الطاولة أو على بيانات بدون تدفق أو قبل تشغيل نظام RO فعليًا. اجمع بيانات أثناء تشغيل طبيعي مؤكد ومستقر، مع مرور المياه في حساس Flow، ووجود عينتي Feed وPermeate ممثلتين على حساسي TDS، وقراءة حرارة صحيحة.

اجمع على الأقل 300 عينة كاملة (5 دقائق تقريبًا عند عينة كل ثانية)، ثم نفذ:

```bash
source .venv/bin/activate
python train_model.py --csv data/normal_baseline.csv --min-rows 300
```

الموديل الناتج:

`models/ro_normal_isolation_forest.joblib`

هذا الموديل يكتشف الانحراف عن بيانات الحالة الطبيعية فقط. لا يستطيع وحده تحديد سبب العطل، ولا إثبات Fouling أو Damage. لا توجد حساسات ضغط في النظام حاليًا، لذلك لا يمكن حساب فرق الضغط. كما أن فولت TDS ليس ppm.

## 6) المراقبة باستخدام الموديل

بعد تدريب الموديل على بيانات طبيعية حقيقية فقط:

```bash
sudo .venv/bin/python ro_hardware_test.py --csv data/live_monitoring.csv --model models/ro_normal_isolation_forest.joblib
```

البرنامج يعرض NORMAL أو ANOMALY ولا يشغّل الريلاي أو الصمامات.

## 7) الريلاي

خريطة أول أربع قنوات: CH1=GPIO5، CH2=GPIO6، CH3=GPIO13، CH4=GPIO19. لا تستخدم برنامج التحكم إلا إذا كانت هذه هي التوصيلات الفعلية. اختبر الريلاي بدون أي صمامات أو أحمال موصلة على COM/NO/NC، وبعد التأكد من كون لوحة الريلاي Active-Low أو Active-High من مواصفاتها. تأكد أيضًا أن مدخل اللوحة يقبل منطق 3.3V.

مثال بعد التأكد من النوع:

```bash
sudo .venv/bin/python relay_manual.py --active-low
```

أو استخدم `--active-high` فقط إذا كانت مواصفات اللوحة تؤكد ذلك. البرنامج يدوي فقط ولا يسمح للموديل بتشغيل الريلاي.

## أمان

- GPIO في الراسبيري 3.3V فقط. لا توصل 5V أو 12V بأي GPIO.
- لا توصل بطارية 12.xV مباشرة بالراسبيري أو ADS1115 أو لوحات TDS أو DS18B20.
- تأكد من كيمياء البطاريات وتوصيلها ووجود BMS وفيوز مناسب قبل استخدامها.
- تأكد من تيار الصمامات وتصنيف نقاط تلامس الريلاي وحماية Flyback قبل توصيل الأحمال.
- لا تربط قرارات AI بتشغيل الصمامات أو المضخة قبل اختبار interlocks ووضع الفشل الآمن ومعايرة الحساسات.
