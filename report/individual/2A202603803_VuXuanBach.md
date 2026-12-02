# Báo cáo cá nhân — Day18 Track3: Memory Systems for AI Agent

## Thông tin và cách tái hiện

- **Họ và tên:** Vũ Xuân Bách
- **MSSV:** `2A202603803`
- **Link repo và commit:** `https://github.com/bachvx1709/K5-L3B-Track3-Day18-VuXuanBach-2A202603803-MemorySystems4Agent`, phát triển từ commit nền `fab9df1` và sẽ cập nhật commit nộp bài khi push
- **Môi trường:** Python `3.13.7`, macOS, môi trường ảo `.venv`
- **Cách cài đặt và chạy lại từ root repo:**
  ```bash
  python3 -m venv .venv && source .venv/bin/activate
  python -m pip install -r lab/config/requirements.txt
  set -o pipefail
  python lab/tools/check_frozen.py
  python lab/tools/test_lab.py lab/tests/autograder -q 2>&1 | tee lab/results/pytest-core.txt
  python lab/tools/test_lab.py lab/tests/student -q 2>&1 | tee lab/results/pytest-student.txt
  python lab/src/benchmark.py 2>&1 | tee lab/results/benchmark.txt
  python lab/tools/test_lab.py -q
  ```

---

## Thiết kế CP1–CP3

1. **Short-term memory theo phiên:** `BaselineAgent` trong `lab/src/agent_baseline.py` chỉ lưu lịch sử chat theo từng `thread_id` trong RAM qua `self.sessions`, không tạo hồ sơ đĩa nên luôn quên khi sang thread mới. Trong khi đó, `AdvancedAgent` trong `lab/src/agent_advanced.py` chỉ giữ lại một cửa sổ các tin nhắn gần nhất theo `keep_messages` mặc định là `4` thông qua `CompactMemoryManager`.
2. **Persistent memory với `User.md`:** Lớp `UserProfileStore` trong `lab/src/memory_store.py` ánh xạ mỗi `user_id` tới một file riêng theo đường dẫn `<root_dir>/<user>/User.md`. Hàm `path_for` chặn đường dẫn thoát khỏi `root_dir` bằng cách từ chối `/`, `\`, `:`, `..`, `\x00` với `ValueError`, chuẩn hóa tên thư mục kèm hash ngắn để tránh đụng độ chữ hoa/thường và kiểm tra `is_relative_to`. Hồ sơ được lưu dưới dạng Markdown `- **key**: value` qua `read_facts` và `upsert_facts`, đồng thời `edit_text` chỉ thay đúng lần xuất hiện đầu tiên.
3. **Compact memory với `CompactMemoryManager`:** Khi một thread có nhiều hơn `keep_messages` tin nhắn và tổng token ước lượng vượt `threshold_tokens`, phần hội thoại cũ được đưa vào `summarize_messages` để rút gọn thành dòng `Facts:` kèm vài gạch đầu dòng ngắn. Ở các lần nén kế tiếp, `CompactMemoryManager.append` kế thừa các fact và phần tóm tắt trước đó để không làm mất dữ kiện quan trọng từ đầu cuộc trò chuyện.

**Estimator, lọc nhiễu và cô lập dữ liệu:**
- Cả hai agent dùng chung hàm `estimate_tokens`: trả về `0` nếu chuỗi rỗng, ngược lại ước lượng bằng cách làm tròn lên độ dài chuỗi đã bỏ khoảng trắng chia cho `4`.
- Hàm `extract_profile_updates` tách câu bằng `vi_text.split_sentences`, bỏ qua câu hỏi, rồi tách mệnh đề nhỏ để loại nhiễu như địa điểm đi họp tạm thời, câu đùa hay mệnh đề phủ định thông tin cũ. Khi có đính chính về nơi ở hoặc nghề nghiệp, `upsert_facts` ghi đè giá trị mới để không nhắc lại thông tin hết hiệu lực; riêng `interests` và `response_style` được gộp thêm các ý mới không mâu thuẫn.
- Trong `AdvancedAgent._reply_offline`, mọi lượt đi qua đúng quy trình: trích xuất fact $\rightarrow$ ghi `User.md` $\rightarrow$ đưa message user vào `CompactMemoryManager` theo khóa ghép `user_id` và `thread_id` để hai user không bao giờ lẫn lịch sử dù trùng tên thread $\rightarrow$ đo `prompt_tokens` từ `User.md`, `summary` và `recent` mà không đếm lặp tin hiện tại $\rightarrow$ trả lời từ `User.md` trên đĩa $\rightarrow$ lưu phản hồi và cộng counter.

---

## Hai bảng benchmark CP4

### Standard Benchmark — `conversations.json` gồm 10 conversations, 101 lượt, 14 câu recall

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 3094 | 13802 | 0.000 | 1.00 | 0 | 0 |
| Advanced | 3450 | 25511 | 1.000 | 5.00 | 522 | 0 |

### Long-Context Stress Benchmark — `advanced_long_context.json` gồm 1 conversation, 16 lượt, 3 câu recall

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 2747 | 22526 | 0.000 | 1.00 | 0 | 0 |
| Advanced | 2849 | 8872 | 1.000 | 5.00 | 382 | 13 |

**Cách tính các chỉ số và kiểm chứng state sạch:**
- **Recall qua `recall_points`:** Chuẩn hóa câu trả lời và `expected_contains` theo Unicode `NFC` + `casefold`. Trả `1.0` nếu đủ mọi chuỗi kỳ vọng, `0.5` nếu khớp một phần và `0.0` nếu không khớp hoặc danh sách kỳ vọng rỗng. Agent không bao giờ được đọc `expected_contains`.
- **Quality qua `heuristic_quality` trên thang `0–5`:** Cộng ba phần rồi kẹp kết quả vào đoạn `0.0` đến `5.0`, gồm `recall_part` bằng `3.5` nhân tỷ lệ ý khớp hoặc `1.5` nếu `expected` rỗng, `clarity_part` bằng `1.0` nếu độ dài nằm từ `10` đến `500` ký tự hoặc `0.5` nếu nằm ngoài khoảng đó, và `structure_part` bằng `0.5` nếu có gạch đầu dòng, dấu `:` hoặc khớp 100%. Giới hạn của công thức này là chỉ đo độ phủ từ khóa và hình thức câu trả lời offline, không đánh giá được ngữ nghĩa tự nhiên của LLM thật.
- **Phạm vi cộng và tính lặp lại:** `run_agent_benchmark` chạy mỗi conversation trên một `train` thread riêng rồi hỏi ngay từng câu recall trên một `recall` thread mới hoàn toàn. Các chỉ số token và compaction cộng tổng cả hai loại thread; `memory_growth_bytes` đo chênh lệch dung lượng `User.md` của các user trong suite. Mỗi suite dùng `tempfile.TemporaryDirectory` riêng nên không bị nhiễm state cũ, và khi chạy lại `benchmark.py` lần thứ hai rồi so bằng `diff -u`, hai kết quả khớp nhau hoàn toàn.

---

## Phân tích và test CP5

**Phân tích kết quả và trade-off:**
- **Nhớ xuyên phiên và qua restart:** Do `AdvancedAgent` đọc trực tiếp `User.md` từ đĩa khi trả lời, việc tạo một instance mới hoàn toàn từ cùng `state_dir` vẫn trả lời đúng ở thread mới với `recall = 1.000`, trong khi `BaselineAgent` chỉ giữ phiên trên RAM nên đạt `0.000`.
- **Hội thoại ngắn ở Standard và hội thoại dài ở Stress:** Ở bộ Standard, mỗi conversation chỉ dài khoảng 10 lượt ngắn nên chưa chạm ngưỡng nén `600` tokens và `Compactions = 0`. Lúc này `AdvancedAgent` phải gánh thêm `User.md` kích thước `522` bytes ở mỗi lượt nên `Prompt tokens processed` cao hơn Baseline, cụ thể là `25,511` so với `13,802`. Ngược lại, ở bộ Stress gồm các lượt rất dài, `AdvancedAgent` nén `13` lần, kéo tổng tải prompt từ `22,526` xuống còn `8,872` tokens, giảm khoảng `60.6%` mà vẫn giữ nguyên `recall = 1.000`.
- **Rủi ro thực tế:** `User.md` tăng kích thước theo thời gian với `522` bytes ở Standard và `382` bytes ở Stress, đồng thời có thể mang lỗi dai dẳng nếu trích xuất nhầm câu đùa hoặc nhiễu thành fact thật. Với compact memory, nén nhiều lần giúp giảm token nhưng có thể làm rơi các chi tiết phụ nằm ngoài `PROFILE_FIELDS`. Ngoài ra, chấm recall bằng so khớp chuỗi không tự phát hiện lỗi phủ định chẳng hạn câu sai chứa cả tên cũ lẫn tên mới, nên cần kiểm tra thêm bằng assertion `not in`.

**Kiểm thử cá nhân và lỗi đã xử lý:**
- Viết đủ 4 test cốt lõi trong `lab/tests/student/test_agents.py` dùng `tmp_path` và `force_offline=True` gồm `test_user_markdown_read_write_edit`, `test_compact_trigger`, `test_cross_session_recall`, `test_compact_reduces_prompt_load_on_long_thread`, cùng 1 ca ngoài dataset là `test_outside_dataset_correction_noise_and_isolation` để kiểm tra tên, địa danh mới, nhiễu `Tokyo` và hai user dùng chung `thread_id`.
- Chạy thử `test_cross_session_recall` với câu ghép `"Mình đang sống ở Đà Lạt và làm data scientist."` thì phát hiện lỗi vì `_extract_profession` chưa bắt mệnh đề nối bằng `"và làm ..."`. Bổ sung nhánh `"và làm"` kết hợp đối chiếu `_ROLE_HINTS` để tránh bắt nhầm động từ thường và chạy lại toàn bộ kiểm tra.
- Log thực tế thu được gồm `lab/results/pytest-core.txt` đạt `27 passed in 0.76s`, `lab/results/pytest-student.txt` đạt `7 passed in 0.32s` với 5 test core cá nhân và 2 test bonus, và `python lab/tools/test_lab.py -q` đạt `54 passed in 1.42s`.

---

## Bonus và tự đánh giá

1. **B1 — Confidence threshold:** Dùng `extract_profile_updates_with_confidence` và `config.confidence_threshold` ở mức `0.7` trong `AdvancedAgent._reply_offline` để chặn các câu mang tính phỏng đoán như `"có lẽ"`, `"chưa chắc"`, `"hình như"` có mức tin cậy `0.45`. Kết quả đối chứng trong `lab/results/bonus-b1-b2.txt` và `lab/tests/student/test_bonus.py` cho thấy khi đặt ngưỡng `0.0`, câu phỏng đoán về `Vũng Tàu` và `data analyst` ghi đè mất fact thật; khi bật ngưỡng `0.7`, hệ thống bỏ qua hai cập nhật tin cậy thấp đó và giữ nguyên `Đà Nẵng`, `backend engineer`.
2. **B2 — Memory decay có kiểm soát:** Theo dõi số lần nhắc `hits` và thời điểm bước `last_step` trong `memory_meta.json`, tính độ lưu giữ qua `apply_decay` theo công thức giảm mũ một nửa mỗi `half_life_steps` nhân hệ số củng cố `1 + 0.35 * (hits - 1)` và chặn trên ở `1.0`. Thử nghiệm tại `step=24` với `half_life_steps=10` và `min_retention=0.35` cho thấy `name` được nhắc 3 lần đạt retention `0.4555` nên vẫn được giữ, còn `location`, `favorite_food`, `pet` chỉ nhắc 1 lần đạt `0.2176–0.2333` nên bị dọn khỏi `User.md`, giúp file giảm từ `123` xuống `42` bytes. Phép thử này cũng chỉ rõ rủi ro quên nhầm fact còn đúng khi recall các mục bị dọn tụt về `0`, nếu không bảo vệ các trường định danh cốt lõi bằng `protected_keys`.

**Tự đánh giá:**
- Hoàn thiện kiến trúc memory ba lớp cho AI Agent gồm trí nhớ theo phiên, hồ sơ bền vững `User.md` và compact memory, vượt qua toàn bộ 27 test autograder, 5 test core cá nhân, 2 bảng benchmark xác định cùng 2 phần mở rộng B1, B2. 
- Học được ba nguyên lý cốt lõi: tách biệt rõ persistent memory với summary theo thread để vừa nhớ xuyên phiên vừa không mất fact khi nén lặp lại; kiểm soát chất lượng tri thức bằng lọc nhiễu, ghi đè correction và ngưỡng tin cậy để tránh lưu sai kéo dài; và đánh giá đồng thời recall lẫn tải prompt trên cả hội thoại ngắn lẫn dài nhằm nhìn rõ đánh đổi giữa độ chính xác và chi phí ngữ cảnh.

---

## AI, tài liệu tham khảo và khó khăn

- **Công cụ AI & nguồn tham khảo:** Sử dụng AI Antigravity để hệ thống hóa yêu cầu, gợi ý cấu trúc tách lớp memory và rà soát các ca biên; đối chiếu kiến thức theo tài liệu trong `docs/` như `contracts.md`, `student_guide.md`, `CHECKPOINTS.md`, `RUBRIC.md` và module `lab/src/vi_text.py`. Chạy kiểm chứng trực tiếp toàn bộ code, test và bảng số liệu trong `.venv`.
- **Khó khăn gặp phải:** Khó khăn lớn nhất là giữ lại các fact sớm trong `CompactMemoryManager` khi hội thoại dài kích hoạt nén nhiều lần liên tiếp. Nếu chỉ tóm tắt đoạn tin nhắn vừa bị đẩy ra thì dữ kiện ở các lượt đầu nhanh chóng biến mất sau vài vòng nén, còn nếu giữ toàn bộ tóm tắt cũ thì `summary` lại phình to và làm mất tác dụng giảm tải prompt. Tách riêng phần `Facts:` được kế thừa qua các lần nén và chỉ giữ lại tối đa 5 gạch đầu dòng tóm tắt gần nhất trong `CompactMemoryManager.append` đã cân bằng được cả hai yêu cầu này.
