# Nhật ký nguồn dữ liệu

> Cập nhật: 13/11/2026

## Nguyên tắc

- Thông số ưu tiên trang chính thức của hãng.
- Giá lấy từ trang bán sản phẩm cụ thể của nhà bán lẻ trong allowlist.
- Mỗi URL phải được mở và kiểm tra tại ngày ghi trong dữ liệu.
- JSON-LD chỉ hỗ trợ thu thập tên, giá và một số thuộc tính thô; không được coi
  là đủ để index nếu thiếu thông số bắt buộc.
- Mọi bản ghi phải qua `source.validate_data --strict`.

## Mẫu đã xác minh cho pipeline

### LAP026 — Apple MacBook Air 13 M4 2025

- Thông số chính hãng: https://support.apple.com/vi-vn/122209
- Giá tham khảo: https://fptshop.com.vn/may-tinh-xach-tay/macbook-air-13-m4-2025-10cpu-8gpu-16gb-256gb?sku=00917100
- Giá ghi nhận ngày 12/11/2026: 24.990.000 VND.
- Trạng thái: đạt schema 2.1 nhưng hiện `out_of_stock`, không được index.

### PHN026 — Samsung Galaxy S25 5G 12GB 256GB

- Thông số chính hãng: https://www.samsung.com/vn/business/smartphones/galaxy-s/galaxy-s25-blueblack-256gb-sm-s931bzkcxxv/
- Giá tham khảo: https://fptshop.com.vn/dien-thoai/samsung-galaxy-s25
- Giá ghi nhận ngày 12/11/2026: 17.690.000 VND.
- Trạng thái: đạt schema 2.1 và còn hàng.

### TAB001 — Samsung Galaxy Tab S10 FE WiFi 8GB 128GB

- Thông số chính hãng: https://www.samsung.com/vn/tablets/galaxy-tab-s/galaxy-tab-s10-fe-gray-128gb-sm-x520nzaaxxv/
- Nguồn hãng bổ sung về chip/sạc: https://news.samsung.com/vn/dong-galaxy-tab-s10-fe-series-mang-den-trai-nghiem-thong-minh-voi-thiet-ke-cao-cap-da-nang
- Giá tham khảo: https://fptshop.com.vn/may-tinh-bang/samsung-galaxy-tab-s10-fe
- Giá ghi nhận ngày 12/11/2026: 12.690.000 VND.
- Trạng thái: đạt schema 2.1 và còn hàng.

## Trạng thái mở rộng

- Bộ legacy: 50 sản phẩm, chưa đạt schema 2.1.
- Đã staging đúng 100 ứng viên giá: 35 laptop, 35 smartphone và 30 tablet.
- Canonical đã đạt: 69 sản phẩm; tất cả 69/69 qua strict validator.
- Tình trạng phục vụ: 64 `in_stock`, 5 `out_of_stock`. Chỉ 64 sản phẩm còn
  hàng được loader cho phép đưa vào index.
- Toàn bộ 69 sản phẩm đã được import vào `data/products.db`; bảng lịch sử có
  69 snapshot và export CSV khớp 69 dòng.
- Mục tiêu cuối: 100 sản phẩm đã xác minh, gồm 35 laptop, 35 smartphone và
  30 tablet.
- Chưa rebuild ChromaDB từ schema mới vì dữ liệu chưa đạt đủ số lượng và cổng
  chất lượng Tuần 3 chưa hoàn thành.

## Các lô mở rộng đã xác minh

### LAP027–LAP030 — Apple MacBook Pro M5 Pro/M5 Max

- Thông số chính hãng: https://www.apple.com/vn/macbook-pro/liquid-retina-xdr-display/specs/
- Giá từng cấu hình: trang sản phẩm trực tiếp của FPT Shop được lưu trong CSV.
- Giá ghi nhận ngày 12/11/2026: từ 79.990.000 đến 130.990.000 VND.
- Trạng thái: 4/4 đạt schema 2.1 nhưng hiện đều `out_of_stock`, không được index.

### PHN027–PHN029 — Samsung Galaxy Z Flip8, A18 và Z Fold8 Ultra

- Thông số chính hãng: trang sản phẩm/model cụ thể trên `samsung.com/vn`.
- Giá từng cấu hình: trang sản phẩm trực tiếp của FPT Shop được lưu trong CSV.
- Giá ghi nhận ngày 12/11/2026: 7.190.000, 30.990.000 và 51.990.000 VND.
- Trạng thái: 3/3 đạt schema 2.1 và còn hàng.

### TAB002–TAB005 — Samsung Galaxy Tab S12 và Tab A11 Plus

- Thông số chính hãng: trang sản phẩm/model cụ thể trên `samsung.com/vn`.
- Giá từng cấu hình: trang sản phẩm trực tiếp của FPT Shop được lưu trong CSV.
- Giá ghi nhận ngày 12/11/2026: từ 8.590.000 đến 38.990.000 VND.
- Hai biến thể Tab A11 Plus FPT báo hết hàng không được đưa vào canonical.
- Trạng thái: 4/4 đạt schema 2.1 và còn hàng.

### PHN030–PHN031 — Xiaomi Redmi 15C và Redmi A7

- Thông số chính hãng: trang thông số model cụ thể trên `mi.com`.
- Giá và SKU: trang sản phẩm trực tiếp của FPT Shop được lưu trong CSV.
- Giá ghi nhận ngày 12/11/2026: 4.490.000 và 3.690.000 VND.
- Trạng thái: 2/2 đạt schema 2.1 và còn hàng.

### TAB006–TAB008 — Huawei MatePad và Lenovo Legion Tab

- Thông số chính hãng: Huawei Việt Nam/Hong Kong và Lenovo PSREF.
- Giá và SKU: trang sản phẩm trực tiếp của FPT Shop được lưu trong CSV.
- Giá ghi nhận ngày 12/11/2026: từ 9.690.000 đến 15.490.000 VND.
- Trạng thái: 3/3 đạt schema 2.1 và còn hàng.
- Một ứng viên Redmi Pad 2 WiFi 4GB 256GB không được nhập vì tổ hợp RAM/bộ nhớ
  trên trang bán lẻ không xuất hiện trong danh sách cấu hình chính hãng.

### LAP031–LAP035 — Laptop văn phòng và gaming đang còn hàng

- Model: ASUS ExpertBook P1, ASUS Vivobook 16, Dell Pro 15 Essential, Lenovo
  IdeaPad Slim 3 và ASUS TUF Gaming A14.
- Thông số chính hãng: ASUS Tech Specs, Dell Owner's Manual và Lenovo PSREF;
  URL model cụ thể được lưu trong CSV.
- Giá và SKU: trang sản phẩm trực tiếp của FPT Shop, kiểm tra ngày 12/11/2026.
- Giá ghi nhận: từ 15.490.000 đến 48.990.000 VND.
- Trạng thái: 5/5 đạt schema 2.2 và còn hàng.
- Pin được lưu theo Wh nếu hãng không công bố runtime. Chỉ Lenovo 50Wh có thêm
  mốc tối đa 12 giờ phát video theo điều kiện thử nghiệm của hãng.

### PHN032–PHN036 — OPPO A6c, Reno16 F 5G, Find X9s 5G, Find X9 Ultra 5G, Find X10 5G

- Thông số chính hãng: trang specs của từng model trên `oppo.com/vn`; URL cụ
  thể được lưu trong `spec_source_url` của CSV.
- Giá và SKU: trang sản phẩm trực tiếp của FPT Shop, khớp đúng 5 SKU
  `00928862`, `00929535`, `00928168`, `00928166`, `00933272`.
- Giá ghi nhận ngày 12/11/2026: từ 4.690.000 đến 45.990.000 VND.
- Trạng thái: 5/5 đạt schema 2.2 và còn hàng, đã qua refresh fail-closed.
- Trang hãng của A6c không nêu số phiên bản ColorOS nên `os` chỉ ghi
  `Android (ColorOS)`, không tự điền số phiên bản chưa có nguồn.

### LAP036–LAP040 — Dell, Lenovo, Gigabyte và Acer

- Model: Dell 15 DC15255, Lenovo LOQ 15AHP11, Gigabyte Gaming A16 và hai cấu
  hình Acer Predator Helios Neo 16.
- Thông số chính hãng: Dell Support, Lenovo PSREF, GIGABYTE Global và Acer Việt
  Nam; URL đúng model được lưu trong từng dòng CSV.
- Giá và SKU: trang sản phẩm trực tiếp của FPT Shop, khớp các SKU `00929581`,
  `00929867`, `00931494`, `00928696` và `00928698`.
- Giá ghi nhận ngày 12/11/2026: từ 23.990.000 đến 54.990.000 VND.
- Trạng thái: 5/5 đạt schema 2.2 và còn hàng, đã qua refresh fail-closed.

### TAB009–TAB013 — Lenovo, Xiaomi và Apple

- Model: Lenovo Idea Tab 5G, Redmi Pad 2 9.7 WiFi, POCO Pad C1 WiFi và iPad Air
  11 M4 ở hai biến thể WiFi/5G.
- Thông số chính hãng: Lenovo PSREF, Xiaomi Global/Việt Nam và Apple Việt Nam;
  URL cụ thể được lưu trong từng dòng CSV.
- Giá và SKU: trang sản phẩm trực tiếp của FPT Shop, khớp các SKU `00932319`,
  `00928308`, `00927898`, `00926485` và `00926421`.
- Giá ghi nhận ngày 12/11/2026: từ 4.790.000 đến 23.490.000 VND.
- Trạng thái: 5/5 đạt schema 2.2 và còn hàng, đã qua refresh fail-closed.

### PHN037–PHN041 — Xiaomi và POCO

- Model: POCO C95 Pro, Redmi 17, Redmi Note 17 Pro 5G, Redmi Note 17 và Redmi
  A7 Pro NFC.
- Thông số chính hãng: các trang specs tương ứng trên Xiaomi Global và Xiaomi
  Việt Nam; URL cụ thể được lưu trong từng dòng CSV.
- Giá và SKU: trang sản phẩm trực tiếp của FPT Shop, khớp các SKU `00932824`,
  `00930531`, `00931003`, `00931031` và `00927439`.
- Giá ghi nhận ngày 12/11/2026: từ 4.490.000 đến 10.190.000 VND.
- Trạng thái: 5/5 đạt schema 2.2 và còn hàng, đã qua refresh fail-closed.

### LAP041–LAP045 — Lenovo và Apple

- Model: Lenovo Yoga Slim 7 14IPH11, IdeaPad Slim 5 14AKP10, Legion 5 15IPH11
  và MacBook Air M5 ở hai kích thước 13/15 inch.
- Thông số chính hãng: Lenovo PSREF theo đúng mã máy và trang thông số MacBook
  Air M5 của Apple Việt Nam; URL cụ thể được lưu trong từng dòng CSV.
- Giá và SKU: trang sản phẩm trực tiếp của FPT Shop, khớp các SKU `00930379`,
  `00923923`, `00927909`, `00927011` và `00926583`.
- Giá ghi nhận ngày 12/11/2026: từ 27.990.000 đến 60.990.000 VND.
- Trạng thái: 5/5 đạt schema 2.2 và còn hàng, đã qua refresh fail-closed.

### PHN042–PHN046 — Xiaomi và HONOR

- Model: Redmi Note 17 Pro Max 5G, Redmi 17 5G, HONOR 600 5G, Xiaomi 17T và
  Xiaomi 17T Pro.
- Thông số chính hãng: Xiaomi Việt Nam và HONOR; URL cấu hình cụ thể được lưu
  trong từng dòng CSV.
- Giá và SKU: trang sản phẩm trực tiếp của FPT Shop, khớp các SKU `00931037`,
  `00930538`, `00928799`, `00928584` và `00928587`.
- Giá ghi nhận ngày 12/11/2026: từ 5.790.000 đến 23.490.000 VND.
- Trạng thái: 5/5 đạt schema 2.2 và còn hàng, đã qua refresh fail-closed.
- Vì đây là lần đầu dữ liệu có hãng HONOR, `source/query.py` đã thêm mapping
  `honor` → `HONOR` cùng test hồi quy để filter khớp metadata canonical.

### TAB014–TAB018 — OPPO, HONOR, REDMAGIC, Lenovo và Xiaomi

- Model: OPPO Pad Mini Matte Display Edition, HONOR Pad X8b, REDMAGIC Astra 2,
  Lenovo Legion Tab Gen 5 và Redmi Pad 2 9.7 4G.
- Thông số chính hãng: OPPO Việt Nam, HONOR, REDMAGIC Global, Lenovo PSREF và
  Xiaomi Việt Nam; URL cấu hình cụ thể được lưu trong từng dòng CSV.
- Giá và SKU: trang sản phẩm trực tiếp của FPT Shop, khớp các SKU `00933458`,
  `00927897`, `00930727`, `00926164` và `00928305`.
- Giá ghi nhận ngày 12/11/2026: từ 5.690.000 đến 24.990.000 VND.
- Trạng thái: 5/5 đạt schema 2.2 và còn hàng, đã qua refresh fail-closed.
- Đã thêm `redmagic.gg` vào allowlist nguồn hãng và mapping `redmagic` →
  `REDMAGIC`, kèm test hồi quy cho cả validator và filter.

### LAP046–LAP050 — MSI và ASUS

- Model: MSI Cyborg 15 Max C13WE-422VN, Cyborg 15 B13WEKG-676VN, Cyborg 15
  B13WFKG-658VN, VenturePro 16 AI A1VEG-003VN và ASUS Vivobook S16
  S5652MA-TK094W.
- Thông số chính hãng: bảng cấu hình đúng hậu tố Việt Nam trên MSI Việt Nam và
  trang tech specs đúng model/P/N trên ASUS Việt Nam.
- Giá và SKU: trang sản phẩm trực tiếp của FPT Shop, khớp các SKU `00931514`,
  `00923912`, `00923911`, `00926562` và `00931467`.
- Giá ghi nhận ngày 12/11/2026: từ 31.490.000 đến 41.990.000 VND.
- Trạng thái: 5/5 đạt schema 2.2 và còn hàng, đã qua refresh fail-closed.

### PHN047–PHN051 — HONOR, Samsung, Xiaomi và OPPO

- Model: HONOR 600s 5G, Samsung Galaxy S26 Plus 5G, Xiaomi 15T 5G, Samsung
  Galaxy A57 5G và OPPO A6t.
- Thông số chính hãng: HONOR Việt Nam, Samsung Việt Nam/Newsroom Việt Nam,
  Xiaomi Việt Nam và OPPO Việt Nam; URL cụ thể được lưu trong từng dòng CSV.
- Giá và SKU: trang sản phẩm trực tiếp của FPT Shop, khớp các SKU `00932096`,
  `00925431`, `00922263`, `00926836` và `00924552`.
- Giá ghi nhận ngày 13/11/2026: từ 4.990.000 đến 24.690.000 VND.
- Trạng thái: 5/5 đạt schema 2.2 và còn hàng, đã qua refresh fail-closed.
- OPPO không công bố công suất sạc vào của A6t trên trang thông số; dữ liệu chỉ
  ghi USB-C và sạc ngược tối đa 5V/1A, không tự suy luận watt sạc vào.
