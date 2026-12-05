# Kết quả theo nhóm câu trên test (phân tích sau khi chốt mô hình)

Ngày 05/12/2026, Lộc yêu cầu tách kết quả test theo nhóm câu, sau khi cả hai mô hình đã chốt và test đã chấm
(main_r3 ngày 25/09, countonly_factual_r3 ngày 25/10). Phân tích này không chọn gì: cùng 6 checkpoint (sha256 trùng file
kết quả test), cùng ứng viên test, cùng định nghĩa nhóm như bảng val (`../alpha-groups/`). Lần chấm test đầu chỉ lưu số
tổng, nên hạng từng câu được tính lại; R@1 của từng seed phải trùng đúng số đã chấm thì mới tách nhóm.

- Script: `scripts/improve/rebuild_test_captions.py` (dựng lại dữ liệu), `scripts/improve/test_groups_countonly.py`
  (tách nhóm). Kết quả: `groups_test.json`, `rebuild_manifest.json`. Log: `logs/`.
- Số liệu trong báo cáo cuối kỳ không đổi. Bảng nhóm của báo cáo vẫn là bảng val.

## Dựng lại dữ liệu test

Bản checkout trên 4090 đã được dọn, và dữ liệu phía câu của test không có trên Drive nhóm. Phía ảnh (`count_v1_test`)
còn trên máy Lộc. Phía câu được dựng lại bằng đúng các hàm cũ, mỗi bước đối chiếu với số đã ghi:

| Bước | Đối chiếu | Kết quả |
|---|---|---|
| Top-50 CLIP val và test (đặc trưng QuickGELU hiện tại) | Số CLIP trùng `metrics_{val,test}.json`; thứ tự ứng viên val trùng `candidates_val.npz` gốc trên Drive | Trùng. 369/531 650 điểm CLIP val (0,07%) lệch một đơn vị ở chữ số thập phân thứ 5 do làm tròn cosine float32 trên CPU khác |
| Đồ thị câu cấp 1 (sng) | SHA-256 trong `data/MANIFEST.md` | Trùng |
| Đồ thị câu FACTUAL-T5 large | Thống kê số lượng trong `../test-prep/manifest_count_v1_test.json`; mọi phần có vector | Trùng (parse trên 4090, batch 64, như lần đầu) |

Bản `top50_*.json` cũ trên máy Lộc là bản đặc trưng GELU (trước lần chạy lại QuickGELU ngày 19/09), được chuyển vào
`experiments/level1/clip_baseline/archive-gelu-local/`. Parse FACTUAL trên RTX 3070 với batch 16 cho 29 933 node chấm
được thay vì 29 952 và 85 khoá phần mới, nên không dùng; bản đó giữ ở `data/processed/parsers/rtx3070-batch16/` và
`rebuild_manifest_rtx3070_batch16.json`.

## Kiểm tra số tổng

| Run | R@1 | R@5 | R@10 | MRR |
|---|---|---|---|---|
| countonly seed 0, 1, 2 | trùng | trùng | trùng | trùng |
| main_r3 seed 0, 1 | trùng | trùng | trùng | trùng |
| main_r3 seed 2 | trùng | lệch 1 câu (72,709 so với 72,700) | trùng | lệch 3,3·10⁻⁶ |

R@1, chỉ số dùng để tách nhóm, trùng ở cả 6 run. Lệch ở main_r3 seed 2 nằm ở một cặp ảnh cạnh nhau quanh hạng 5, phù hợp
với mức lệch làm tròn của điểm CLIP nêu trên. MRR theo nhóm của main_r3 vì vậy có thể lệch tới mức đó.

## Kết quả (R@1 test, %)

Cách đo giống bảng val: main_r3 và countonly là mean ± std qua 3 seed; khoảng tin cậy 95% (KTC) bằng bootstrap ghép cặp
theo câu (2 000 lần, rng 2026); p là Welch giữa 3 seed countonly và 3 seed main_r3.

| Nhóm | N | CLIP | main_r3 | countonly | countonly − CLIP [KTC 95%] | countonly − main_r3 [KTC 95%] | p | MRR CLIP / main_r3 / countonly |
|---|---|---|---|---|---|---|---|---|
| Tất cả | 10 696 | 39,32 | 45,77 ± 0,23 | 47,95 ± 0,15 | +8,62 [7,89; 9,36] | +2,18 [1,67; 2,69] | 0,0005 | 52,00 / 58,14 / 60,15 |
| Có số nêu rõ | 1 314 (12,3%) | 46,80 | 52,82 ± 0,20 | 55,94 ± 0,33 | +9,13 [6,92; 11,39] | +3,12 [1,55; 4,72] | 0,0005 | 59,24 / 64,62 / 67,47 |
| Không có số nêu rõ | 9 382 (87,7%) | 38,28 | 44,78 ± 0,29 | 46,83 ± 0,20 | +8,55 [7,78; 9,33] | +2,04 [1,51; 2,61] | 0,001 | 50,99 / 57,23 / 59,12 |
| Có ≥1 quan hệ | 10 413 (97,4%) | 39,49 | 45,94 ± 0,26 | 48,21 ± 0,15 | +8,72 [7,97; 9,45] | +2,27 [1,75; 2,79] | 0,0007 | 52,18 / 58,35 / 60,43 |
| Chỉ vật thể | 283 (2,6%) | 33,22 | 39,69 ± 1,34 | 38,28 ± 0,54 | +5,06 [1,30; 8,95] | −1,41 [−5,06; 1,88] | 0,20 | 45,40 / 50,45 / 49,71 |
| 1 vật thể | 250 (2,3%) | 32,80 | 38,00 ± 1,44 | 36,27 ± 0,23 | +3,47 [−0,27; 7,20] | −1,73 [−5,47; 2,13] | 0,17 | 44,65 / 48,77 / 47,65 |
| 2 vật thể | 3 840 (35,9%) | 36,12 | 40,68 ± 0,36 | 42,49 ± 0,18 | +6,37 [5,18; 7,53] | +1,81 [0,97; 2,65] | 0,004 | 49,04 / 53,49 / 55,30 |
| ≥3 vật thể | 6 606 (61,8%) | 41,43 | 49,03 ± 0,23 | 51,56 ± 0,13 | +10,13 [9,15; 11,16] | +2,53 [1,86; 3,19] | 0,0003 | 54,00 / 61,20 / 63,44 |

Không câu test nào có 0 vật thể.

## So với val

| Nhóm | countonly − CLIP, val | countonly − CLIP, test | countonly − main_r3, val | countonly − main_r3, test |
|---|---|---|---|---|
| Tất cả | +9,78 | +8,62 | +2,43 | +2,18 |
| Có số nêu rõ | +9,85 | +9,13 | +3,37 | +3,12 |
| Chỉ vật thể | −0,80 | +5,06 | −1,72 | −1,41 |
| 2 vật thể | +6,74 | +6,37 | +1,54 | +1,81 |
| ≥3 vật thể | +11,92 | +10,13 | +3,11 | +2,53 |

- Xu hướng theo số vật thể giữ nguyên trên test: mức tăng so với CLIP là +6,37 điểm ở câu 2 vật thể và +10,13 điểm ở câu
  từ 3 vật thể; so với main_r3 là +1,81 và +2,53, cả hai KTC đều nằm trên 0.
- Câu nêu số lượng: mức tăng so với main_r3 là +3,12 điểm, so với +2,04 ở câu không nêu số, giống val.
- Nhóm chỉ vật thể đổi dấu so với CLIP: −0,80 trên val, +5,06 trên test. Nhóm này nhỏ (283 và 291 câu), KTC rộng (khoảng
  ±4 điểm). So với main_r3, cả val và test đều âm nhưng KTC chứa 0. Kết luận chắc chắn được cho nhóm này là đồ thị không
  giúp rõ như ở câu nhiều vật thể; không kết luận được mô hình kém CLIP ở nhóm này.
