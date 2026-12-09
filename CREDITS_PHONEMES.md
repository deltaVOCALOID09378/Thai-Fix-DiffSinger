# เครดิตเจ้าของชุดหน่วยเสียงและระบบ Phonemizer (Phoneme & Phonemizer Credits)

เอกสารนี้รวบรวมรายชื่อผู้พัฒนา เจ้าของชุดหน่วยเสียง และชุมชนผู้สร้างระบบ Phonemizer สำหรับ **Thai-Fix-DiffSinger (DELTA SYNTH Edition)** ทั้ง 5 ชุดภาษา โดยยึดมาตรฐานหน่วยเสียงภาษาไทยของ **PRINTmov** เป็นหลักในทุกกรณี

---

## 1. ชุดภาษาที่รองรับและเครดิตเจ้าของหน่วยเสียง

| รหัส | ภาษา | ชุดหน่วยเสียง / มาตรฐาน | เจ้าของ / ผู้พัฒนา (Credit) | แหล่งอ้างอิง |
| :--- | :--- | :--- | :--- | :--- |
| `th` | ไทย (Thai) | PRINTmov Thai DiffSinger v24.08.05 | **PRINTmov (Printto Magicbeat)**, `@tigermeat_` (DIFFS TH Plugin) | https://thaids.printmov.com/ |
| `en` | อังกฤษ (English) | ARPAbet / CMUdict (EN ARPA) | **Carnegie Mellon University**, **stakira** & **OpenUtau Contributors** | https://github.com/openutau/OpenUtau/wiki/Phonemizers |
| `ja` | ญี่ปุ่น (Japanese) | Romaji / Kana DiffSinger Standard | **openvpi (DiffSinger)**, **stakira** & **OpenUtau Contributors** | https://github.com/openutau/OpenUtau |
| `zh` | จีน (Mandarin Chinese) | Opencpop Phoneme Set | **Opencpop Team (wenet-e2e)** & **openvpi (DiffSinger)** | https://github.com/openvpi/DiffSinger |
| `ko` | เกาหลี (Korean) | Korean Hangul DiffSinger (`DIFFS KO`) | **OpenUtau Korean Phonemizer Contributors** | https://github.com/openutau/OpenUtau |
| `fr` | ฝรั่งเศส (French) | Millefeuille French DiffSinger | **Millefeuille Team**: Spose (`@imsupposed2`), Mim (`@mimsynth`), Gyromancy (`@GyromancyX`), Hibya, Kaiji, Kei, Valshamr (Special Thanks: `@tigermeat_`, `@C5G4D4A3`) | https://github.com/imsupposedto/Millefeuille-DiffSinger-French |
| `es` | สเปน (Spanish) | Namine Criss / `DIFFS ES+` | **CrissZ3R0VZ** (Namine Criss Spanish Dataset) & **nobodyP** (`DiffSingerSpanishPlusPhonemizer`) | https://github.com/openutau/OpenUtau |
| `pt` | โปรตุเกส / บราซิล (Portuguese / BRAPA) | `DIFFS BRAPA` | **Team BRAPA** & **overdramatic** | https://github.com/Team-BRAPA/diffs_brapa_phonemizer |
| `de` | เยอรมัน (German) | `DIFFS DE MARZ` | **MARZ** & **OpenUtau German Phonemizer Contributors** | https://github.com/openutau/OpenUtau |
| `ru` | รัสเซีย (Russian) | `DIFFS RU` | **OpenUtau Russian Phonemizer Contributors** | https://github.com/openutau/OpenUtau |
| `it` | อิตาลี (Italian) | `DIFFS IT` | **OpenUtau Italian Phonemizer Contributors** | https://github.com/openutau/OpenUtau |
| `fi` | ฟินแลนด์ (Finnish) | Finnish IPA-Romanized | **OpenUtau Nordic / Community Phonemizer Contributors** | https://github.com/openutau/OpenUtau |
| `pl` | โปแลนด์ (Polish) | Polish DiffSinger Phoneme Set | **OpenUtau European Phonemizer Contributors** | https://github.com/openutau/OpenUtau |
| `nl` | ดัตช์ (Dutch) | Dutch DiffSinger Phoneme Set | **OpenUtau European Phonemizer Contributors** | https://github.com/openutau/OpenUtau |
| `sv` | สวีเดน (Swedish) | Swedish DiffSinger Phoneme Set | **OpenUtau Nordic Phonemizer Contributors** | https://github.com/openutau/OpenUtau |

---

## 2. การแบ่งแพ็คภาษาสำหรับใช้งาน (5 Language Packs)

1. **Pack 1 — Full Release 7 ภาษา (`TH EN JP CH KO FR ES`)**: เซ็ตคลังเสียงแบบเต็มรูปแบบ แนะนำให้ใช้เมื่อฝึกฝนและเทรนจนชำนาญแล้วเท่านั้น
2. **Pack 2 — Basic 3 ภาษา (`TH EN JP`)**: เซ็ตเริ่มต้นสำหรับฝึกฝน ทดสอบ Pipeline และขัดเกลาฝีมือการเทรนทั้งหมด (ไม่มีคำนำหน้า `ja/`)
3. **Pack 3 — Asia 4 ภาษา (`TH EN JP CH`)**: แพ็ค 4 ภาษา เพิ่มภาษาจีน (Opencpop)
4. **Pack 4 — Asia 5 ภาษา (`TH EN JP CH KO`)**: แพ็ค 5 ภาษา เพิ่มภาษาเกาหลี
5. **Pack 5 — Global & Europe 15 ภาษา (`TH EN JP CH KO FR ES RU DE FI IT PT PL NL SV`)**: แพ็ค 15 ภาษารวมภาษาหลักในยุโรปและเอเชีย

---

## 3. โครงสร้างและการปรับแต่งระบบ
- **System Integration & Thai Tuning**: **DELTA SYNTH** (`https://github.com/deltaVOCALOID09378/Thai-Fix-DiffSinger`)
