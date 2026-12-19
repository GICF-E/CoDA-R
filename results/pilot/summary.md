# Pilot · P1 / P2 / P3

本组开发实验用于选择正式 CoDA-R 实验的训练配置。P1 从相同 CFR+ 蒸馏起点出发，P2 和 P3 从随机初始化出发。
P2 和 P3 共用四百万局日程的前缀，末段指前缀的最后 20%。开发种子不参加正式统计。

完成 246/246 格。

## 单网络部署

| Environment | Method | Deploy | n | tail_mean | tail_worst | at_budget | auc |
|---|---|---|---:|---|---|---|---|
| goofspiel4 | P1 constant lr | single | 3 | 0.1891 [0.01019, 0.3743] | 0.2549 [0.1363, 0.5153] | 0.2318 [0.0001424, 0.5153] | 0.1325 [0.05298, 0.193] |
| goofspiel4 | P1 floor 0.25 | single | 3 | 0.05756 [0.0003002, 0.1021] | 0.1108 [0.0003157, 0.1962] | 0.04975 [0.0002987, 0.1021] | 0.06488 [0.01995, 0.1516] |
| goofspiel4 | P1 four epochs | single | 3 | 0.1635 [0.08004, 0.249] | 0.2275 [0.1066, 0.2828] | 0.2077 [0.1066, 0.2479] | 0.09809 [0.08352, 0.1688] |
| goofspiel4 | P1 full | single | 3 | 0.1138 [0.05104, 0.1271] | 0.1521 [0.1043, 0.2298] | 0.1184 [0.04019, 0.1446] | 0.08356 [0.05345, 0.1929] |
| goofspiel4 | P1 high lr | single | 3 | 0.3806 [0.2055, 0.7083] | 0.4271 [0.222, 0.7296] | 0.41 [0.222, 0.7077] | 0.2851 [0.2093, 0.303] |
| goofspiel4 | P1 legacy settings | single | 3 | 0.473 [0.405, 0.5426] | 0.4906 [0.4734, 0.5549] | 0.4784 [0.433, 0.5222] | 0.4341 [0.2839, 0.4793] |
| goofspiel4 | P1 low entropy | single | 3 | 0.1967 [0.1666, 0.3312] | 0.2444 [0.1732, 0.3865] | 0.2115 [0.1629, 0.3639] | 0.1828 [0.1309, 0.222] |
| goofspiel4 | P1 no KL stop | single | 3 | 0.1138 [0.05104, 0.1271] | 0.1521 [0.1043, 0.2298] | 0.1184 [0.04019, 0.1446] | 0.08356 [0.05345, 0.1929] |
| goofspiel4 | P1 one epoch | single | 3 | 0.1136 [0.05116, 0.2175] | 0.1265 [0.05294, 0.2193] | 0.1139 [0.05082, 0.2193] | 0.09139 [0.03783, 0.1433] |
| goofspiel4 | P1 one seat | single | 3 | 0.04214 [0.02776, 0.07828] | 0.1061 [0.04984, 0.2872] | 0.04937 [0.02421, 0.07618] | 0.07326 [0.02834, 0.1107] |
| goofspiel4 | P1 unit variance | single | 3 | 0.2046 [0.04215, 0.4168] | 0.2529 [0.08553, 0.4327] | 0.2105 [0.05572, 0.4206] | 0.1613 [0.06318, 0.1845] |
| goofspiel4 | P2 constant entropy 0.01 | single | 3 | 0.9857 [0.9151, 0.9999] | 0.9859 [0.9157, 1] | 0.9857 [0.915, 1] | 0.9262 [0.7516, 0.9651] |
| goofspiel4 | P2 constant entropy 0.05 | single | 3 | 0.88 [0.2847, 0.9999] | 0.9338 [0.6054, 1] | 0.9334 [0.6054, 1] | 0.8278 [0.234, 0.9618] |
| goofspiel4 | P2 constant entropy 0.1 | single | 3 | 0.5082 [0.2525, 0.9997] | 0.7825 [0.6353, 0.9999] | 0.4533 [0.186, 0.9998] | 0.5045 [0.3288, 0.9551] |
| goofspiel4 | P2 constant entropy 0.2 | single | 3 | 0.3681 [0.3353, 0.5255] | 0.6721 [0.6019, 0.7647] | 0.4973 [0.3471, 0.7419] | 0.3234 [0.2084, 0.519] |
| goofspiel4 | P2 emag | single | 3 | 0.9999 [0.9998, 1] | 0.9999 [0.9999, 1] | 0.9999 [0.9999, 1] | 0.9714 [0.9703, 0.9719] |
| goofspiel4 | P2 inverse sqrt lr | single | 3 | 0.5795 [0.2397, 0.9997] | 0.6855 [0.4995, 0.9999] | 0.6223 [0.4995, 0.9999] | 0.6071 [0.2494, 0.9588] |
| goofspiel4 | P2 mmd | single | 3 | 1 [0.9999, 1] | 1 [0.9999, 1] | 1 [0.9999, 1] | 0.9775 [0.9774, 0.978] |
| goofspiel4 | P2 outer KL | single | 3 | 0.9999 [0.9999, 1] | 1 [0.9999, 1] | 0.9999 [0.9999, 1] | 0.9714 [0.97, 0.9718] |
| goofspiel4 | P2 pfsp | single | 3 | 0.4694 [0.2482, 0.9234] | 0.7338 [0.5192, 0.9766] | 0.6532 [0.03542, 0.9766] | 0.5423 [0.4443, 0.6838] |
| goofspiel4 | P2 rnad | single | 3 | 0.4995 [0.3947, 0.9997] | 0.7406 [0.5707, 0.9998] | 0.4024 [0.0673, 0.9998] | 0.4422 [0.2524, 0.9553] |
| goofspiel4 | P2 selfplay | single | 3 | 1 [0.9999, 1] | 1 [0.9999, 1] | 1 [0.9999, 1] | 0.9777 [0.9776, 0.9781] |
| goofspiel4 | P2 ufsp | single | 3 | 0.8491 [0.6695, 0.9829] | 0.9646 [0.8602, 0.9963] | 0.8744 [0.8095, 0.9963] | 0.7227 [0.6907, 0.7974] |
| goofspiel4 | P3 c 1.5 | single | 3 | 0.1854 [0.05838, 0.4158] | 0.4546 [0.3278, 0.7225] | 0.2945 [0.02694, 0.5803] | 0.254 [0.1079, 0.4217] |
| goofspiel4 | P3 c 7.5 | single | 3 | 0.2909 [0.09402, 0.5061] | 0.5112 [0.3614, 0.7064] | 0.2701 [0.1566, 0.7064] | 0.4607 [0.2339, 0.7077] |
| goofspiel4 | P3 capacity 16 | single | 3 | 0.175 [0.1377, 0.2583] | 0.616 [0.4752, 0.7856] | 0.3316 [0.1364, 0.3776] | 0.4665 [0.2562, 0.6702] |
| goofspiel4 | P3 exact losses | single | 3 | 0.182 [0.09525, 0.3091] | 0.3485 [0.296, 0.4546] | 0.278 [0.09479, 0.3918] | 0.3052 [0.1389, 0.4669] |
| goofspiel4 | P3 full | single | 3 | 0.175 [0.1377, 0.2583] | 0.616 [0.4752, 0.7856] | 0.3316 [0.1364, 0.3776] | 0.4665 [0.2562, 0.6702] |
| goofspiel4 | P3 kappa 32 | single | 3 | 0.1463 [0.1167, 0.1827] | 0.3937 [0.3154, 0.42] | 0.1452 [0.1221, 0.2336] | 0.2517 [0.2002, 0.4] |
| goofspiel4 | P3 kappa 64 | single | 3 | 0.1032 [0.05982, 0.2512] | 0.3716 [0.2907, 0.4006] | 0.1799 [9.048e-05, 0.4006] | 0.2717 [0.1894, 0.3182] |
| goofspiel4 | P3 kappa 8 | single | 3 | 0.2214 [0.1111, 0.5002] | 0.3223 [0.1975, 0.6798] | 0.2135 [0.08142, 0.4412] | 0.3159 [0.1804, 0.6973] |
| goofspiel4 | P3 long BR | single | 3 | 0.6111 [0.1395, 0.9105] | 0.7837 [0.4204, 0.9624] | 0.5974 [0.08858, 0.9624] | 0.6296 [0.2166, 0.8602] |
| goofspiel4 | P3 no oracle | single | 3 | 0.5862 [0.1064, 0.8524] | 0.7974 [0.5627, 0.9086] | 0.6214 [0.1022, 0.7641] | 0.5628 [0.3233, 0.7932] |
| goofspiel4 | P3 no probes | single | 3 | 0.1907 [0.1689, 0.2004] | 0.4259 [0.3841, 0.5494] | 0.2319 [0.1265, 0.3519] | 0.4442 [0.2631, 0.564] |
| goofspiel4 | P3 no snapshots | single | 3 | 0.1626 [0.1273, 0.174] | 0.5166 [0.3482, 0.8485] | 0.1487 [0.09506, 0.3124] | 0.2824 [0.2037, 0.6676] |
| goofspiel4 | P3 no snapshots + probes 16 | single | 3 | 0.22 [0.1555, 0.3066] | 0.5147 [0.4662, 0.5569] | 0.2481 [0.1922, 0.2698] | 0.257 [0.1465, 0.5359] |
| goofspiel4 | P3 normalized field | single | 3 | 0.2272 [0.1174, 0.4821] | 0.3478 [0.2042, 0.7305] | 0.2187 [0.003107, 0.4661] | 0.2619 [0.1368, 0.5632] |
| goofspiel4 | P3 post probes | single | 3 | 0.1644 [0.1154, 0.3276] | 0.4033 [0.2043, 0.8464] | 0.2017 [0.02902, 0.492] | 0.4337 [0.1631, 0.5795] |
| goofspiel4 | P3 probes 16 | single | 3 | 0.1801 [0.1178, 0.2198] | 0.4573 [0.4318, 0.4819] | 0.1147 [0.04246, 0.1294] | 0.3343 [0.1993, 0.3948] |
| goofspiel4 | P3 probes 32 | single | 3 | 0.2027 [0.1467, 0.3108] | 0.396 [0.3082, 0.4794] | 0.1627 [0.1119, 0.305] | 0.269 [0.1614, 0.3681] |
| goofspiel4 | P3 short BR | single | 3 | 0.1446 [0.1315, 0.1607] | 0.4265 [0.2915, 0.5075] | 0.1555 [0.03032, 0.2389] | 0.2957 [0.2054, 0.455] |
| leduc_poker | P1 constant lr | single | 3 | 0.1528 [0.09927, 0.2246] | 0.2169 [0.1123, 0.3152] | 0.1572 [0.1006, 0.1983] | 0.153 [0.1357, 0.1982] |
| leduc_poker | P1 floor 0.25 | single | 3 | 0.1572 [0.1381, 0.1883] | 0.2604 [0.2238, 0.2707] | 0.1311 [0.103, 0.1683] | 0.1731 [0.1335, 0.1975] |
| leduc_poker | P1 four epochs | single | 3 | 0.2112 [0.1766, 0.2268] | 0.2919 [0.2652, 0.3944] | 0.1574 [0.1417, 0.1767] | 0.2406 [0.1982, 0.2524] |
| leduc_poker | P1 full | single | 3 | 0.1388 [0.1187, 0.2013] | 0.2427 [0.1921, 0.375] | 0.1444 [0.09387, 0.1823] | 0.2033 [0.1818, 0.2439] |
| leduc_poker | P1 high lr | single | 3 | 0.3007 [0.2836, 0.3174] | 0.4668 [0.4329, 0.4907] | 0.2813 [0.2083, 0.3876] | 0.3002 [0.2898, 0.3508] |
| leduc_poker | P1 legacy settings | single | 3 | 0.79 [0.5369, 0.9946] | 0.9612 [0.7336, 1.379] | 0.8535 [0.7336, 1.007] | 0.5979 [0.4058, 0.6785] |
| leduc_poker | P1 low entropy | single | 3 | 0.1789 [0.1593, 0.2626] | 0.3132 [0.2697, 0.322] | 0.132 [0.09662, 0.161] | 0.1426 [0.1117, 0.1662] |
| leduc_poker | P1 no KL stop | single | 3 | 0.1388 [0.1187, 0.2013] | 0.2427 [0.1921, 0.375] | 0.1444 [0.09387, 0.1823] | 0.2033 [0.1818, 0.2439] |
| leduc_poker | P1 one epoch | single | 3 | 0.117 [0.06471, 0.1349] | 0.145 [0.08834, 0.1605] | 0.1189 [0.0376, 0.1605] | 0.1232 [0.07132, 0.1395] |
| leduc_poker | P1 one seat | single | 3 | 0.2389 [0.1644, 0.284] | 0.2894 [0.1887, 0.3802] | 0.2006 [0.1389, 0.229] | 0.2136 [0.1972, 0.2927] |
| leduc_poker | P1 unit variance | single | 3 | 0.1388 [0.1187, 0.2013] | 0.2427 [0.1921, 0.375] | 0.1444 [0.09387, 0.1823] | 0.2033 [0.1818, 0.2439] |
| leduc_poker | P2 constant entropy 0.01 | single | 3 | 0.8695 [0.8344, 0.9389] | 1.07 [1.029, 1.128] | 0.8817 [0.8663, 0.9453] | 1.415 [1.374, 1.488] |
| leduc_poker | P2 constant entropy 0.05 | single | 3 | 0.6945 [0.6857, 0.7356] | 1.04 [0.987, 1.06] | 0.7376 [0.7147, 0.7692] | 1.356 [1.314, 1.398] |
| leduc_poker | P2 constant entropy 0.1 | single | 3 | 0.5834 [0.579, 0.5893] | 1.018 [1.013, 1.028] | 0.5824 [0.5686, 0.5923] | 1.314 [1.284, 1.344] |
| leduc_poker | P2 constant entropy 0.2 | single | 3 | 0.5716 [0.5566, 0.6048] | 1.041 [1.003, 1.077] | 0.5462 [0.4832, 0.581] | 1.297 [1.257, 1.348] |
| leduc_poker | P2 emag | single | 3 | 0.5113 [0.5076, 0.5144] | 0.9685 [0.9337, 0.9855] | 0.4693 [0.4606, 0.5054] | 1.248 [1.242, 1.264] |
| leduc_poker | P2 inverse sqrt lr | single | 3 | 0.8731 [0.843, 0.9584] | 1.308 [1.272, 1.415] | 0.8088 [0.7642, 0.8866] | 1.527 [1.502, 1.607] |
| leduc_poker | P2 mmd | single | 3 | 0.4889 [0.4785, 0.5224] | 0.8101 [0.8041, 0.8318] | 0.5317 [0.5163, 0.5492] | 1.201 [1.171, 1.224] |
| leduc_poker | P2 outer KL | single | 3 | 0.4957 [0.4827, 0.502] | 0.7921 [0.7545, 0.8119] | 0.4749 [0.4442, 0.4827] | 1.195 [1.17, 1.24] |
| leduc_poker | P2 pfsp | single | 3 | 0.8005 [0.7393, 0.8543] | 1.352 [1.312, 1.389] | 0.6813 [0.6144, 0.7359] | 1.54 [1.522, 1.578] |
| leduc_poker | P2 rnad | single | 3 | 0.5755 [0.5566, 0.5868] | 1.023 [0.9758, 1.041] | 0.5707 [0.5544, 0.5769] | 1.299 [1.289, 1.346] |
| leduc_poker | P2 selfplay | single | 3 | 0.4887 [0.4762, 0.5069] | 0.7866 [0.7448, 0.8727] | 0.4773 [0.4714, 0.4837] | 1.194 [1.135, 1.215] |
| leduc_poker | P2 ufsp | single | 3 | 0.7757 [0.7553, 0.8671] | 1.386 [1.317, 1.496] | 0.666 [0.6407, 0.7663] | 1.548 [1.505, 1.637] |
| leduc_poker | P3 c 1.5 | single | 3 | 0.6605 [0.5916, 0.689] | 1.198 [1.132, 1.22] | 0.5864 [0.5672, 0.5927] | 1.403 [1.348, 1.44] |
| leduc_poker | P3 c 7.5 | single | 3 | 0.8159 [0.8077, 0.821] | 1.323 [1.245, 1.358] | 0.7332 [0.7013, 0.7566] | 1.515 [1.472, 1.557] |
| leduc_poker | P3 capacity 16 | single | 3 | 0.6516 [0.6425, 0.6614] | 1.204 [1.157, 1.216] | 0.5932 [0.5741, 0.6293] | 1.404 [1.383, 1.429] |
| leduc_poker | P3 exact losses | single | 3 | 0.6537 [0.6161, 0.686] | 1.197 [1.163, 1.269] | 0.5996 [0.5123, 0.6199] | 1.399 [1.366, 1.465] |
| leduc_poker | P3 full | single | 3 | 0.6516 [0.6425, 0.6614] | 1.204 [1.157, 1.216] | 0.5932 [0.5741, 0.6293] | 1.404 [1.383, 1.429] |
| leduc_poker | P3 kappa 32 | single | 3 | 0.6479 [0.6069, 0.6772] | 1.155 [1.137, 1.194] | 0.6251 [0.5747, 0.661] | 1.383 [1.361, 1.44] |
| leduc_poker | P3 kappa 64 | single | 3 | 0.6332 [0.6148, 0.6789] | 1.189 [1.143, 1.263] | 0.6066 [0.5604, 0.6206] | 1.394 [1.359, 1.456] |
| leduc_poker | P3 kappa 8 | single | 3 | 0.6751 [0.6655, 0.6978] | 1.215 [1.202, 1.225] | 0.6252 [0.613, 0.6457] | 1.418 [1.406, 1.445] |
| leduc_poker | P3 long BR | single | 3 | 0.614 [0.613, 0.6166] | 1.128 [1.097, 1.146] | 0.6042 [0.5936, 0.6432] | 1.384 [1.367, 1.413] |
| leduc_poker | P3 no oracle | single | 3 | 0.614 [0.613, 0.6166] | 1.128 [1.097, 1.146] | 0.6042 [0.5936, 0.6432] | 1.384 [1.367, 1.413] |
| leduc_poker | P3 no probes | single | 3 | 0.6055 [0.5828, 0.6327] | 1.127 [1.096, 1.155] | 0.5731 [0.5334, 0.6214] | 1.349 [1.317, 1.391] |
| leduc_poker | P3 no snapshots | single | 3 | 0.6081 [0.6002, 0.6318] | 1.131 [1.04, 1.18] | 0.5695 [0.5463, 0.5893] | 1.339 [1.285, 1.399] |
| leduc_poker | P3 no snapshots + probes 16 | single | 3 | 0.6041 [0.6028, 0.6046] | 1.131 [1.04, 1.18] | 0.5848 [0.5667, 0.6006] | 1.338 [1.285, 1.393] |
| leduc_poker | P3 normalized field | single | 3 | 0.6396 [0.6239, 0.657] | 1.191 [1.144, 1.218] | 0.5975 [0.585, 0.6097] | 1.393 [1.355, 1.444] |
| leduc_poker | P3 post probes | single | 3 | 0.6698 [0.6593, 0.6872] | 1.192 [1.144, 1.211] | 0.5859 [0.561, 0.6093] | 1.411 [1.387, 1.453] |
| leduc_poker | P3 probes 16 | single | 3 | 0.6141 [0.6039, 0.6256] | 1.151 [1.11, 1.191] | 0.5923 [0.5536, 0.6192] | 1.369 [1.35, 1.416] |
| leduc_poker | P3 probes 32 | single | 3 | 0.6472 [0.6021, 0.6793] | 1.145 [1.123, 1.186] | 0.6404 [0.6204, 0.6724] | 1.389 [1.361, 1.423] |
| leduc_poker | P3 short BR | single | 3 | 0.6971 [0.6869, 0.7106] | 1.193 [1.19, 1.2] | 0.6236 [0.5836, 0.6364] | 1.439 [1.43, 1.463] |

诊断（逐格均值再平均）：

| Environment | Method | pool_mass | 池采样份额 | 无梯度份额 | ESS | 末段熵 | oracle 占比 | learner 占比 | 漏洞 (漏检) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| goofspiel4 | P1 constant lr | — | — | 0 | — | 0.000619 | 0 | 1 | — (—) |
| goofspiel4 | P1 floor 0.25 | — | — | 0 | — | 0.000971 | 0 | 1 | — (—) |
| goofspiel4 | P1 four epochs | — | — | 0 | — | 0.000807 | 0 | 1 | — (—) |
| goofspiel4 | P1 full | — | — | 0 | — | 0.000707 | 0 | 1 | — (—) |
| goofspiel4 | P1 high lr | — | — | 0 | — | 0.000448 | 0 | 1 | — (—) |
| goofspiel4 | P1 legacy settings | — | — | 0 | — | 0.000404 | 0 | 1 | — (—) |
| goofspiel4 | P1 low entropy | — | — | 0 | — | 0.000561 | 0 | 1 | — (—) |
| goofspiel4 | P1 no KL stop | — | — | 0 | — | 0.000707 | 0 | 1 | — (—) |
| goofspiel4 | P1 one epoch | — | — | 0 | — | 0.000873 | 0 | 1 | — (—) |
| goofspiel4 | P1 one seat | — | — | 0 | — | 0.00105 | 0 | 1 | — (—) |
| goofspiel4 | P1 unit variance | — | — | 0 | — | 0.000618 | 0 | 1 | — (—) |
| goofspiel4 | P2 constant entropy 0.01 | — | — | 0 | — | 7.52e-05 | 0 | 1 | — (—) |
| goofspiel4 | P2 constant entropy 0.05 | — | — | 0 | — | 0.000157 | 0 | 1 | — (—) |
| goofspiel4 | P2 constant entropy 0.1 | — | — | 0 | — | 0.000454 | 0 | 1 | — (—) |
| goofspiel4 | P2 constant entropy 0.2 | — | — | 0 | — | 0.0273 | 0 | 1 | — (—) |
| goofspiel4 | P2 emag | — | — | 0 | — | 8.98e-05 | 0 | 1 | — (—) |
| goofspiel4 | P2 inverse sqrt lr | — | — | 0 | — | 0.000548 | 0 | 1 | — (—) |
| goofspiel4 | P2 mmd | — | — | 0 | — | 9.71e-05 | 0 | 1 | — (—) |
| goofspiel4 | P2 outer KL | — | — | 0 | — | 0.000101 | 0 | 1 | — (—) |
| goofspiel4 | P2 pfsp | 0.5 | 0.514 | 0.125 | 0.997 | 0.0862 | 0.082 | 0.803 | 5 (0) |
| goofspiel4 | P2 rnad | — | — | 0 | — | 0.000378 | 0 | 1 | — (—) |
| goofspiel4 | P2 selfplay | — | — | 0 | — | 8.25e-05 | 0 | 1 | — (—) |
| goofspiel4 | P2 ufsp | 0.5 | 0.514 | 0.125 | 0.999 | 0.0727 | 0.082 | 0.803 | 41 (0) |
| goofspiel4 | P3 c 1.5 | 0.0165 | 0.0347 | 0.125 | 0.984 | 0.00994 | 0.082 | 0.803 | 7 (4) |
| goofspiel4 | P3 c 7.5 | 0.111 | 0.115 | 0.125 | 0.956 | 0.026 | 0.082 | 0.803 | 10 (4) |
| goofspiel4 | P3 capacity 16 | 0.038 | 0.0552 | 0.125 | 0.979 | 0.00969 | 0.082 | 0.803 | 7 (4) |
| goofspiel4 | P3 exact losses | 0.0284 | 0.0354 | 0.125 | 0.988 | 0.00242 | 0.082 | 0.803 | 52 (7) |
| goofspiel4 | P3 full | 0.038 | 0.0552 | 0.125 | 0.979 | 0.00969 | 0.082 | 0.803 | 7 (4) |
| goofspiel4 | P3 kappa 32 | 0.0357 | 0.0522 | 0.125 | 0.979 | 0.0144 | 0.082 | 0.803 | 14 (10) |
| goofspiel4 | P3 kappa 64 | 0.0134 | 0.0301 | 0.125 | 0.984 | 0.00275 | 0.082 | 0.803 | 7 (5) |
| goofspiel4 | P3 kappa 8 | 0.054 | 0.0706 | 0.125 | 0.977 | 0.024 | 0.082 | 0.803 | 9 (4) |
| goofspiel4 | P3 long BR | 0.0319 | 0.0481 | 0.125 | 0.978 | 0.0046 | 0.0801 | 0.805 | 4 (1) |
| goofspiel4 | P3 no oracle | 0.00213 | 0.0219 | 0.125 | 0.981 | 0.000289 | 0 | 0.875 | 0 (0) |
| goofspiel4 | P3 no probes | 0.0625 | 0.0969 | 0.0294 | 0.946 | 0.0201 | 0.082 | 0.918 | 18 (13) |
| goofspiel4 | P3 no snapshots | 0.0419 | 0.0448 | 0.0995 | 0.989 | 0.0154 | 0.082 | 0.827 | 9 (5) |
| goofspiel4 | P3 no snapshots + probes 16 | 0.0371 | 0.0396 | 0.0249 | 0.991 | 0.00953 | 0.082 | 0.895 | 10 (6) |
| goofspiel4 | P3 normalized field | 0.0284 | 0.0446 | 0.125 | 0.981 | 0.00756 | 0.082 | 0.803 | 5 (2) |
| goofspiel4 | P3 post probes | 0.0377 | 0.0539 | 0.125 | 0.973 | 0.0051 | 0.082 | 0.803 | 3 (2) |
| goofspiel4 | P3 probes 16 | 0.0332 | 0.0503 | 0.0312 | 0.98 | 0.018 | 0.082 | 0.889 | 15 (12) |
| goofspiel4 | P3 probes 32 | 0.0268 | 0.0445 | 0.0625 | 0.98 | 0.0102 | 0.082 | 0.861 | 8 (5) |
| goofspiel4 | P3 short BR | 0.0232 | 0.0425 | 0.125 | 0.981 | 0.00435 | 0.0967 | 0.79 | 4 (2) |
| leduc_poker | P1 constant lr | — | — | 0 | — | 0.368 | 0 | 1 | — (—) |
| leduc_poker | P1 floor 0.25 | — | — | 0 | — | 0.4 | 0 | 1 | — (—) |
| leduc_poker | P1 four epochs | — | — | 0 | — | 0.389 | 0 | 1 | — (—) |
| leduc_poker | P1 full | — | — | 0 | — | 0.384 | 0 | 1 | — (—) |
| leduc_poker | P1 high lr | — | — | 0 | — | 0.385 | 0 | 1 | — (—) |
| leduc_poker | P1 legacy settings | — | — | 0 | — | 0.339 | 0 | 1 | — (—) |
| leduc_poker | P1 low entropy | — | — | 0 | — | 0.367 | 0 | 1 | — (—) |
| leduc_poker | P1 no KL stop | — | — | 0 | — | 0.384 | 0 | 1 | — (—) |
| leduc_poker | P1 one epoch | — | — | 0 | — | 0.388 | 0 | 1 | — (—) |
| leduc_poker | P1 one seat | — | — | 0 | — | 0.394 | 0 | 1 | — (—) |
| leduc_poker | P1 unit variance | — | — | 0 | — | 0.384 | 0 | 1 | — (—) |
| leduc_poker | P2 constant entropy 0.01 | — | — | 0 | — | 0.367 | 0 | 1 | — (—) |
| leduc_poker | P2 constant entropy 0.05 | — | — | 0 | — | 0.487 | 0 | 1 | — (—) |
| leduc_poker | P2 constant entropy 0.1 | — | — | 0 | — | 0.553 | 0 | 1 | — (—) |
| leduc_poker | P2 constant entropy 0.2 | — | — | 0 | — | 0.621 | 0 | 1 | — (—) |
| leduc_poker | P2 emag | — | — | 0 | — | 0.565 | 0 | 1 | — (—) |
| leduc_poker | P2 inverse sqrt lr | — | — | 0 | — | 0.606 | 0 | 1 | — (—) |
| leduc_poker | P2 mmd | — | — | 0 | — | 0.535 | 0 | 1 | — (—) |
| leduc_poker | P2 outer KL | — | — | 0 | — | 0.538 | 0 | 1 | — (—) |
| leduc_poker | P2 pfsp | 0.5 | 0.51 | 0.125 | 1 | 0.583 | 0.0596 | 0.823 | 7 (0) |
| leduc_poker | P2 rnad | — | — | 0 | — | 0.551 | 0 | 1 | — (—) |
| leduc_poker | P2 selfplay | — | — | 0 | — | 0.537 | 0 | 1 | — (—) |
| leduc_poker | P2 ufsp | 0.5 | 0.51 | 0.125 | 1 | 0.585 | 0.0596 | 0.823 | 6 (0) |
| leduc_poker | P3 c 1.5 | 0.0727 | 0.0873 | 0.125 | 0.991 | 0.576 | 0.0596 | 0.823 | 6 (2) |
| leduc_poker | P3 c 7.5 | 0.34 | 0.334 | 0.125 | 0.864 | 0.572 | 0.0596 | 0.823 | 4 (1) |
| leduc_poker | P3 capacity 16 | 0.139 | 0.15 | 0.125 | 0.981 | 0.57 | 0.0596 | 0.823 | 4 (1) |
| leduc_poker | P3 exact losses | 0.0503 | 0.0601 | 0.125 | 0.994 | 0.578 | 0.0596 | 0.823 | 43 (0) |
| leduc_poker | P3 full | 0.139 | 0.15 | 0.125 | 0.981 | 0.57 | 0.0596 | 0.823 | 4 (1) |
| leduc_poker | P3 kappa 32 | 0.1 | 0.112 | 0.125 | 0.989 | 0.568 | 0.0596 | 0.823 | 4 (2) |
| leduc_poker | P3 kappa 64 | 0.0709 | 0.0828 | 0.125 | 0.992 | 0.568 | 0.0596 | 0.823 | 4 (1) |
| leduc_poker | P3 kappa 8 | 0.18 | 0.19 | 0.125 | 0.968 | 0.569 | 0.0596 | 0.823 | 5 (2) |
| leduc_poker | P3 long BR | 0.0941 | 0.104 | 0.125 | 0.988 | 0.561 | 0 | 0.875 | 0 (0) |
| leduc_poker | P3 no oracle | 0.0941 | 0.104 | 0.125 | 0.988 | 0.561 | 0 | 0.875 | 0 (0) |
| leduc_poker | P3 no probes | 0.0995 | 0.129 | 0.0256 | 0.965 | 0.552 | 0.0596 | 0.94 | 3 (1) |
| leduc_poker | P3 no snapshots | 0.0534 | 0.0597 | 0.067 | 0.994 | 0.567 | 0.0596 | 0.877 | 2 (0) |
| leduc_poker | P3 no snapshots + probes 16 | 0.0522 | 0.0571 | 0.0167 | 0.994 | 0.565 | 0.0596 | 0.925 | 1 (1) |
| leduc_poker | P3 normalized field | 0.137 | 0.148 | 0.125 | 0.982 | 0.582 | 0.0596 | 0.823 | 4 (1) |
| leduc_poker | P3 post probes | 0.126 | 0.138 | 0.125 | 0.984 | 0.572 | 0.0596 | 0.823 | 2 (0) |
| leduc_poker | P3 probes 16 | 0.111 | 0.12 | 0.0313 | 0.984 | 0.561 | 0.0596 | 0.911 | 3 (2) |
| leduc_poker | P3 probes 32 | 0.132 | 0.142 | 0.0626 | 0.982 | 0.56 | 0.0596 | 0.882 | 4 (1) |
| leduc_poker | P3 short BR | 0.156 | 0.168 | 0.125 | 0.978 | 0.579 | 0.0908 | 0.795 | 2 (1) |

训练前估计与同一策略的全树真值对照。无真值或分母为零时记为 —。

| Environment | Method | probe share | MAE | field L1 | precision | recall | update KL | clip |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| goofspiel4 | P1 constant lr | 0 | — | — | — | — | 5.48e-06 | 3.98e-05 |
| goofspiel4 | P1 floor 0.25 | 0 | — | — | — | — | 3.74e-06 | 3.14e-05 |
| goofspiel4 | P1 four epochs | 0 | — | — | — | — | 1.13e-05 | 0.000106 |
| goofspiel4 | P1 full | 0 | — | — | — | — | 3.49e-06 | 3.05e-05 |
| goofspiel4 | P1 high lr | 0 | — | — | — | — | 2.4e-05 | 7.12e-05 |
| goofspiel4 | P1 legacy settings | 0 | — | — | — | — | 0.00124 | 0.00114 |
| goofspiel4 | P1 low entropy | 0 | — | — | — | — | 1.46e-06 | 2.37e-05 |
| goofspiel4 | P1 no KL stop | 0 | — | — | — | — | 3.49e-06 | 3.05e-05 |
| goofspiel4 | P1 one epoch | 0 | — | — | — | — | 2.44e-07 | 0 |
| goofspiel4 | P1 one seat | 0 | — | — | — | — | 4.27e-06 | 5.09e-05 |
| goofspiel4 | P1 unit variance | 0 | — | — | — | — | 3.24e-05 | 5e-05 |
| goofspiel4 | P2 constant entropy 0.01 | 0 | — | — | — | — | 0.000115 | 0.000128 |
| goofspiel4 | P2 constant entropy 0.05 | 0 | — | — | — | — | 0.000119 | 0.000167 |
| goofspiel4 | P2 constant entropy 0.1 | 0 | — | — | — | — | 0.000133 | 0.000204 |
| goofspiel4 | P2 constant entropy 0.2 | 0 | — | — | — | — | 0.000273 | 0.000548 |
| goofspiel4 | P2 emag | 0 | — | — | — | — | 0.000123 | 0.000182 |
| goofspiel4 | P2 inverse sqrt lr | 0 | — | — | — | — | 0.000111 | 0.000124 |
| goofspiel4 | P2 mmd | 0 | — | — | — | — | 0.000143 | 0.000243 |
| goofspiel4 | P2 outer KL | 0 | — | — | — | — | 0.000123 | 0.000178 |
| goofspiel4 | P2 pfsp | 0.115 | 0.0282 | — | 0.0186 | 1 | 0.000992 | 0.00378 |
| goofspiel4 | P2 rnad | 0 | — | — | — | — | 0.000133 | 0.000211 |
| goofspiel4 | P2 selfplay | 0 | — | — | — | — | 0.000144 | 0.00025 |
| goofspiel4 | P2 ufsp | 0.115 | 0.0183 | — | 0.158 | 1 | 0.00049 | 0.00149 |
| goofspiel4 | P3 c 1.5 | 0.115 | 0.0269 | 0.0158 | 0.173 | 0.528 | 0.000468 | 0.00139 |
| goofspiel4 | P3 c 7.5 | 0.115 | 0.0286 | 0.104 | 0.272 | 0.638 | 0.00186 | 0.00641 |
| goofspiel4 | P3 capacity 16 | 0.115 | 0.0266 | 0.0341 | 0.154 | 0.468 | 0.000837 | 0.00259 |
| goofspiel4 | P3 exact losses | 0.115 | 0 | 0 | 0.427 | 0.908 | 0.000517 | 0.00119 |
| goofspiel4 | P3 full | 0.115 | 0.0266 | 0.0341 | 0.154 | 0.468 | 0.000837 | 0.00259 |
| goofspiel4 | P3 kappa 32 | 0.115 | 0.0297 | 0.0527 | 0.305 | 0.265 | 0.000903 | 0.00297 |
| goofspiel4 | P3 kappa 64 | 0.115 | 0.0213 | 0.0212 | 0.156 | 0.283 | 0.000377 | 0.00124 |
| goofspiel4 | P3 kappa 8 | 0.115 | 0.0315 | 0.0422 | 0.272 | 0.657 | 0.00108 | 0.00348 |
| goofspiel4 | P3 long BR | 0.115 | 0.017 | 0.0228 | 0.235 | 0.762 | 0.000723 | 0.0019 |
| goofspiel4 | P3 no oracle | 0.125 | 0.00782 | 0.00287 | 0 | — | 0.000132 | 0.000216 |
| goofspiel4 | P3 no probes | 0 | 0.0465 | 0.11 | 0.318 | 0.277 | 0.00141 | 0.00489 |
| goofspiel4 | P3 no snapshots | 0.0913 | 0.0429 | 0.0451 | 0.248 | 0.361 | 0.00103 | 0.00334 |
| goofspiel4 | P3 no snapshots + probes 16 | 0.0228 | 0.0582 | 0.0594 | 0.373 | 0.421 | 0.000999 | 0.00352 |
| goofspiel4 | P3 normalized field | 0.115 | 0.0273 | 0.0191 | 0.315 | 0.744 | 0.000642 | 0.00186 |
| goofspiel4 | P3 post probes | 0.115 | 0.0311 | 0.0304 | 0.0769 | 0.188 | 0.000852 | 0.00263 |
| goofspiel4 | P3 probes 16 | 0.0287 | 0.0428 | 0.075 | 0.267 | 0.452 | 0.000975 | 0.00351 |
| goofspiel4 | P3 probes 32 | 0.0574 | 0.0346 | 0.0362 | 0.167 | 0.14 | 0.00072 | 0.00237 |
| goofspiel4 | P3 short BR | 0.113 | 0.0327 | 0.0242 | 0.143 | 0.417 | 0.000468 | 0.00157 |
| leduc_poker | P1 constant lr | 0 | — | — | — | — | 0.00217 | 0.00426 |
| leduc_poker | P1 floor 0.25 | 0 | — | — | — | — | 0.00118 | 0.00151 |
| leduc_poker | P1 four epochs | 0 | — | — | — | — | 0.00244 | 0.0111 |
| leduc_poker | P1 full | 0 | — | — | — | — | 0.00108 | 0.00148 |
| leduc_poker | P1 high lr | 0 | — | — | — | — | 0.00404 | 0.0176 |
| leduc_poker | P1 legacy settings | 0 | — | — | — | — | 0.00966 | 0.0615 |
| leduc_poker | P1 low entropy | 0 | — | — | — | — | 0.00101 | 0.0011 |
| leduc_poker | P1 no KL stop | 0 | — | — | — | — | 0.00108 | 0.00148 |
| leduc_poker | P1 one epoch | 0 | — | — | — | — | 0.000215 | 3.53e-05 |
| leduc_poker | P1 one seat | 0 | — | — | — | — | 0.00118 | 0.00238 |
| leduc_poker | P1 unit variance | 0 | — | — | — | — | 0.00108 | 0.00148 |
| leduc_poker | P2 constant entropy 0.01 | 0 | — | — | — | — | 0.000464 | 0.000228 |
| leduc_poker | P2 constant entropy 0.05 | 0 | — | — | — | — | 0.000491 | 0.000104 |
| leduc_poker | P2 constant entropy 0.1 | 0 | — | — | — | — | 0.000463 | 8.19e-05 |
| leduc_poker | P2 constant entropy 0.2 | 0 | — | — | — | — | 0.000304 | 1.43e-05 |
| leduc_poker | P2 emag | 0 | — | — | — | — | 0.000335 | 2.36e-05 |
| leduc_poker | P2 inverse sqrt lr | 0 | — | — | — | — | 6.97e-05 | 0 |
| leduc_poker | P2 mmd | 0 | — | — | — | — | 0.000392 | 4.71e-05 |
| leduc_poker | P2 outer KL | 0 | — | — | — | — | 0.000406 | 4.44e-05 |
| leduc_poker | P2 pfsp | 0.118 | 0.0207 | — | 0.0407 | 1 | 0.000269 | 1.32e-05 |
| leduc_poker | P2 rnad | 0 | — | — | — | — | 0.000471 | 8.13e-05 |
| leduc_poker | P2 selfplay | 0 | — | — | — | — | 0.000392 | 3.12e-05 |
| leduc_poker | P2 ufsp | 0.118 | 0.0223 | — | 0.0386 | 1 | 0.000241 | 4.7e-06 |
| leduc_poker | P3 c 1.5 | 0.118 | 0.0213 | 0.0661 | 0.0753 | 0.639 | 0.000299 | 2.26e-05 |
| leduc_poker | P3 c 7.5 | 0.118 | 0.022 | 0.316 | 0.0459 | 0.667 | 0.000242 | 2.42e-05 |
| leduc_poker | P3 capacity 16 | 0.118 | 0.0213 | 0.117 | 0.0546 | 0.7 | 0.00028 | 2.15e-05 |
| leduc_poker | P3 exact losses | 0.118 | 0 | 0 | 0.195 | 1 | 0.00029 | 1.49e-05 |
| leduc_poker | P3 full | 0.118 | 0.0213 | 0.117 | 0.0546 | 0.7 | 0.00028 | 2.15e-05 |
| leduc_poker | P3 kappa 32 | 0.118 | 0.0169 | 0.0983 | 0.0443 | 0.517 | 0.000299 | 1.96e-05 |
| leduc_poker | P3 kappa 64 | 0.118 | 0.013 | 0.0664 | 0.0599 | 0.767 | 0.00031 | 1.95e-05 |
| leduc_poker | P3 kappa 8 | 0.118 | 0.0247 | 0.151 | 0.0457 | 0.538 | 0.000276 | 1.33e-05 |
| leduc_poker | P3 long BR | 0.125 | 0.0204 | 0.0778 | 0 | — | 0.000312 | 2.59e-05 |
| leduc_poker | P3 no oracle | 0.125 | 0.0204 | 0.0778 | 0 | — | 0.000312 | 2.59e-05 |
| leduc_poker | P3 no probes | 0 | 0.0219 | 0.0854 | 0.0607 | 0.75 | 0.000412 | 6.53e-05 |
| leduc_poker | P3 no snapshots | 0.063 | 0.0117 | 0.0714 | 0.0692 | 1 | 0.000354 | 2.54e-05 |
| leduc_poker | P3 no snapshots + probes 16 | 0.0157 | 0.0159 | 0.0774 | 0.0278 | 0.333 | 0.000426 | 5.12e-05 |
| leduc_poker | P3 normalized field | 0.118 | 0.02 | 0.125 | 0.0637 | 0.775 | 0.00028 | 2.2e-05 |
| leduc_poker | P3 post probes | 0.118 | 0.0201 | 0.122 | 0.0339 | 0.889 | 0.000299 | 1.15e-05 |
| leduc_poker | P3 probes 16 | 0.0294 | 0.0243 | 0.104 | 0.025 | 0.25 | 0.000394 | 6.06e-05 |
| leduc_poker | P3 probes 32 | 0.0588 | 0.0225 | 0.13 | 0.0463 | 0.639 | 0.000407 | 4.98e-05 |
| leduc_poker | P3 short BR | 0.114 | 0.0209 | 0.152 | 0.0283 | 0.667 | 0.000312 | 2.65e-05 |

## 逐 seed 配对差（前者 - 后者，越负越好）

| Environment | Pair | Metric | n | IQM [95% CI] | wins / losses |
|---|---|---|---:|---|---|
| goofspiel4 | P1 unit variance - P1 full | tail_mean | 3 | 0.09078 [-0.08494, 0.3658] | 1 / 2 |
| goofspiel4 | P1 unit variance - P1 full | tail_worst | 3 | 0.05816 [-0.05907, 0.3283] | 1 / 2 |
| goofspiel4 | P1 unit variance - P1 full | at_budget | 3 | 0.09208 [-0.08888, 0.3804] | 1 / 2 |
| goofspiel4 | P1 floor 0.25 - P1 full | tail_mean | 3 | -0.03558 [-0.1268, 0.009705] | 2 / 1 |
| goofspiel4 | P1 floor 0.25 - P1 full | tail_worst | 3 | -0.04435 [-0.1443, 0.01277] | 2 / 1 |
| goofspiel4 | P1 floor 0.25 - P1 full | at_budget | 3 | -0.04208 [-0.1443, 0.00882] | 2 / 1 |
| goofspiel4 | P1 low entropy - P1 full | tail_mean | 3 | 0.1205 [0.04043, 0.2042] | 0 / 3 |
| goofspiel4 | P1 low entropy - P1 full | tail_worst | 3 | 0.08569 [-0.003178, 0.2419] | 1 / 2 |
| goofspiel4 | P1 low entropy - P1 full | at_budget | 3 | 0.1274 [0.05411, 0.2193] | 0 / 3 |
| goofspiel4 | P1 constant lr - P1 full | tail_mean | 3 | 0.07527 [-0.04086, 0.2472] | 1 / 2 |
| goofspiel4 | P1 constant lr - P1 full | tail_worst | 3 | 0.08139 [-0.01045, 0.3707] | 1 / 2 |
| goofspiel4 | P1 constant lr - P1 full | at_budget | 3 | 0.1135 [-0.04005, 0.3707] | 1 / 2 |
| goofspiel4 | P1 high lr - P1 full | tail_mean | 3 | 0.2663 [0.07929, 0.6573] | 0 / 3 |
| goofspiel4 | P1 high lr - P1 full | tail_worst | 3 | 0.275 [-0.007796, 0.6253] | 1 / 2 |
| goofspiel4 | P1 high lr - P1 full | at_budget | 3 | 0.285 [0.09064, 0.6675] | 0 / 3 |
| goofspiel4 | P1 one epoch - P1 full | tail_mean | 3 | 0.03734 [-0.07593, 0.0913] | 1 / 2 |
| goofspiel4 | P1 one epoch - P1 full | tail_worst | 3 | -0.01938 [-0.09165, 0.01742] | 2 / 1 |
| goofspiel4 | P1 one epoch - P1 full | at_budget | 3 | 0.04107 [-0.09378, 0.08793] | 1 / 2 |
| goofspiel4 | P1 four epochs - P1 full | tail_mean | 3 | 0.08724 [-0.04704, 0.1228] | 1 / 2 |
| goofspiel4 | P1 four epochs - P1 full | tail_worst | 3 | 0.05226 [-0.03803, 0.1396] | 1 / 2 |
| goofspiel4 | P1 four epochs - P1 full | at_budget | 3 | 0.1018 [-0.03803, 0.1827] | 1 / 2 |
| goofspiel4 | P1 no KL stop - P1 full | tail_mean | 3 | 0 [0, 0] | 0 / 0 |
| goofspiel4 | P1 no KL stop - P1 full | tail_worst | 3 | 0 [0, 0] | 0 / 0 |
| goofspiel4 | P1 no KL stop - P1 full | at_budget | 3 | 0 [0, 0] | 0 / 0 |
| goofspiel4 | P1 one seat - P1 full | tail_mean | 3 | -0.07212 [-0.09844, 0.02723] | 2 / 1 |
| goofspiel4 | P1 one seat - P1 full | tail_worst | 3 | -0.05851 [-0.1549, 0.1828] | 2 / 1 |
| goofspiel4 | P1 one seat - P1 full | at_budget | 3 | -0.07562 [-0.1072, 0.03599] | 2 / 1 |
| goofspiel4 | P1 legacy settings - P1 full | tail_mean | 3 | 0.363 [0.3464, 0.4155] | 0 / 3 |
| goofspiel4 | P1 legacy settings - P1 full | tail_worst | 3 | 0.3559 [0.249, 0.4103] | 0 / 3 |
| goofspiel4 | P1 legacy settings - P1 full | at_budget | 3 | 0.3751 [0.3475, 0.3928] | 0 / 3 |
| goofspiel4 | P3 post probes - P3 full | tail_mean | 3 | -0.007932 [-0.02762, 0.06932] | 2 / 1 |
| goofspiel4 | P3 post probes - P3 full | tail_worst | 3 | -0.2149 [-0.4434, 0.2377] | 2 / 1 |
| goofspiel4 | P3 post probes - P3 full | at_budget | 3 | -0.01366 [-0.3399, 0.1144] | 1 / 2 |
| goofspiel4 | P3 no probes - P3 full | tail_mean | 3 | 0.01567 [-0.05788, 0.03118] | 1 / 2 |
| goofspiel4 | P3 no probes - P3 full | tail_worst | 3 | -0.2008 [-0.2363, -0.06973] | 3 / 0 |
| goofspiel4 | P3 no probes - P3 full | at_budget | 3 | -0.1041 [-0.2425, 0.2155] | 2 / 1 |
| goofspiel4 | P3 exact losses - P3 full | tail_mean | 3 | -0.03137 [-0.08641, 0.1714] | 2 / 1 |
| goofspiel4 | P3 exact losses - P3 full | tail_worst | 3 | -0.2871 [-0.4505, -0.02059] | 3 / 0 |
| goofspiel4 | P3 exact losses - P3 full | at_budget | 3 | -0.05364 [-0.2828, 0.2554] | 2 / 1 |
| goofspiel4 | P3 no oracle - P3 full | tail_mean | 3 | 0.3638 [-0.05719, 0.7147] | 1 / 2 |
| goofspiel4 | P3 no oracle - P3 full | tail_worst | 3 | 0.1332 [0.08752, 0.2195] | 0 / 3 |
| goofspiel4 | P3 no oracle - P3 full | at_budget | 3 | 0.2854 [-0.0342, 0.3952] | 1 / 2 |
| goofspiel4 | P3 long BR - P3 full | tail_mean | 3 | 0.3887 [-0.02401, 0.7728] | 1 / 2 |
| goofspiel4 | P3 long BR - P3 full | tail_worst | 3 | 0.1455 [-0.05482, 0.221] | 1 / 2 |
| goofspiel4 | P3 long BR - P3 full | at_budget | 3 | 0.2614 [-0.04778, 0.5934] | 1 / 2 |
| goofspiel4 | P3 short BR - P3 full | tail_mean | 3 | -0.03047 [-0.09759, -0.006224] | 3 / 0 |
| goofspiel4 | P3 short BR - P3 full | tail_worst | 3 | -0.1895 [-0.4941, 0.03226] | 2 / 1 |
| goofspiel4 | P3 short BR - P3 full | at_budget | 3 | -0.1761 [-0.3473, 0.1025] | 2 / 1 |
| goofspiel4 | P3 capacity 16 - P3 full | tail_mean | 3 | 0 [0, 0] | 0 / 0 |
| goofspiel4 | P3 capacity 16 - P3 full | tail_worst | 3 | 0 [0, 0] | 0 / 0 |
| goofspiel4 | P3 capacity 16 - P3 full | at_budget | 3 | 0 [0, 0] | 0 / 0 |
| goofspiel4 | P3 no snapshots - P3 full | tail_mean | 3 | -0.03305 [-0.08432, 0.03083] | 2 / 1 |
| goofspiel4 | P3 no snapshots - P3 full | tail_worst | 3 | -0.0326 [-0.2606, 0.06287] | 1 / 2 |
| goofspiel4 | P3 no snapshots - P3 full | at_budget | 3 | -0.1873 [-0.2739, 0.176] | 2 / 1 |
| goofspiel4 | P3 normalized field - P3 full | tail_mean | 3 | 0.01544 [-0.06734, 0.3444] | 2 / 1 |
| goofspiel4 | P3 normalized field - P3 full | tail_worst | 3 | -0.2433 [-0.3208, -0.05515] | 3 / 0 |
| goofspiel4 | P3 normalized field - P3 full | at_budget | 3 | -0.1005 [-0.1669, 0.09715] | 2 / 1 |
| goofspiel4 | P3 kappa 8 - P3 full | tail_mean | 3 | 0.04634 [-0.1472, 0.3624] | 1 / 2 |
| goofspiel4 | P3 kappa 8 - P3 full | tail_worst | 3 | -0.2269 [-0.4113, -0.1058] | 3 / 0 |
| goofspiel4 | P3 kappa 8 - P3 full | at_budget | 3 | -0.001805 [-0.2962, 0.07224] | 1 / 2 |
| goofspiel4 | P3 kappa 32 - P3 full | tail_mean | 3 | -0.02873 [-0.1416, 0.04502] | 2 / 1 |
| goofspiel4 | P3 kappa 32 - P3 full | tail_worst | 3 | -0.2157 [-0.3789, -0.1598] | 3 / 0 |
| goofspiel4 | P3 kappa 32 - P3 full | at_budget | 3 | -0.1384 [-0.2468, -0.007537] | 3 / 0 |
| goofspiel4 | P3 kappa 64 - P3 full | tail_mean | 3 | -0.05891 [-0.1985, 0.08763] | 2 / 1 |
| goofspiel4 | P3 kappa 64 - P3 full | tail_worst | 3 | -0.2913 [-0.4011, -0.07462] | 3 / 0 |
| goofspiel4 | P3 kappa 64 - P3 full | at_budget | 3 | -0.156 [-0.3689, 0.2642] | 2 / 1 |
| goofspiel4 | P3 probes 16 - P3 full | tail_mean | 3 | -0.01599 [-0.03853, 0.02221] | 2 / 1 |
| goofspiel4 | P3 probes 16 - P3 full | tail_worst | 3 | -0.1587 [-0.3037, -0.04339] | 3 / 0 |
| goofspiel4 | P3 probes 16 - P3 full | at_budget | 3 | -0.2212 [-0.3265, -0.007297] | 3 / 0 |
| goofspiel4 | P3 probes 32 - P3 full | tail_mean | 3 | 0.02763 [-0.1116, 0.1731] | 1 / 2 |
| goofspiel4 | P3 probes 32 - P3 full | tail_worst | 3 | -0.1977 [-0.3886, -0.1294] | 3 / 0 |
| goofspiel4 | P3 probes 32 - P3 full | at_budget | 3 | -0.08637 [-0.2657, 0.003445] | 2 / 1 |
| goofspiel4 | P3 c 1.5 - P3 full | tail_mean | 3 | 0.01036 [-0.1999, 0.278] | 2 / 1 |
| goofspiel4 | P3 c 1.5 - P3 full | tail_worst | 3 | -0.09823 [-0.281, -0.05591] | 3 / 0 |
| goofspiel4 | P3 c 1.5 - P3 full | at_budget | 3 | -0.04149 [-0.1094, 0.2113] | 2 / 1 |
| goofspiel4 | P3 c 7.5 - P3 full | tail_mean | 3 | 0.06852 [-0.06951, 0.3684] | 1 / 2 |
| goofspiel4 | P3 c 7.5 - P3 full | tail_worst | 3 | -0.1048 [-0.1138, -0.07926] | 3 / 0 |
| goofspiel4 | P3 c 7.5 - P3 full | at_budget | 3 | 0.03837 [-0.1882, 0.3374] | 1 / 2 |
| goofspiel4 | P3 no snapshots + probes 16 - P3 full | tail_mean | 3 | 0.01549 [-0.0439, 0.1689] | 2 / 1 |
| goofspiel4 | P3 no snapshots + probes 16 - P3 full | tail_worst | 3 | -0.08096 [-0.2693, -0.00902] | 3 / 0 |
| goofspiel4 | P3 no snapshots + probes 16 - P3 full | at_budget | 3 | -0.08129 [-0.1123, 0.05586] | 2 / 1 |
| goofspiel4 | P3 no snapshots + probes 16 - P3 no snapshots | tail_mean | 3 | 0.05466 [0.0282, 0.1381] | 0 / 3 |
| goofspiel4 | P3 no snapshots + probes 16 - P3 no snapshots | tail_worst | 3 | -0.02694 [-0.3322, 0.2088] | 2 / 1 |
| goofspiel4 | P3 no snapshots + probes 16 - P3 no snapshots | at_budget | 3 | 0.106 [-0.1202, 0.1616] | 1 / 2 |
| goofspiel4 | P3 no snapshots + probes 16 - P3 probes 16 | tail_mean | 3 | 0.02285 [-0.03022, 0.1888] | 2 / 1 |
| goofspiel4 | P3 no snapshots + probes 16 - P3 probes 16 | tail_worst | 3 | 0.04524 [0.03437, 0.09939] | 0 / 3 |
| goofspiel4 | P3 no snapshots + probes 16 - P3 probes 16 | at_budget | 3 | 0.1399 [0.06316, 0.2142] | 0 / 3 |
| goofspiel4 | P3 full - P2 selfplay | tail_mean | 3 | -0.8249 [-0.8622, -0.7416] | 3 / 0 |
| goofspiel4 | P3 full - P2 selfplay | tail_worst | 3 | -0.3839 [-0.5248, -0.2144] | 3 / 0 |
| goofspiel4 | P3 full - P2 selfplay | at_budget | 3 | -0.6683 [-0.8636, -0.6223] | 3 / 0 |
| goofspiel4 | P3 full - P2 rnad | tail_mean | 3 | -0.3245 [-0.862, -0.1364] | 3 / 0 |
| goofspiel4 | P3 full - P2 rnad | tail_worst | 3 | -0.1246 [-0.2142, -0.09545] | 3 / 0 |
| goofspiel4 | P3 full - P2 rnad | at_budget | 3 | -0.187 [-0.6309, 0.3103] | 2 / 1 |
| goofspiel4 | P3 full - P2 mmd | tail_mean | 3 | -0.8249 [-0.8622, -0.7416] | 3 / 0 |
| goofspiel4 | P3 full - P2 mmd | tail_worst | 3 | -0.3839 [-0.5248, -0.2143] | 3 / 0 |
| goofspiel4 | P3 full - P2 mmd | at_budget | 3 | -0.6683 [-0.8636, -0.6223] | 3 / 0 |
| goofspiel4 | P3 full - P2 emag | tail_mean | 3 | -0.8249 [-0.8622, -0.7415] | 3 / 0 |
| goofspiel4 | P3 full - P2 emag | tail_worst | 3 | -0.3839 [-0.5247, -0.2143] | 3 / 0 |
| goofspiel4 | P3 full - P2 emag | at_budget | 3 | -0.6683 [-0.8636, -0.6223] | 3 / 0 |
| goofspiel4 | P3 full - P2 ufsp | tail_mean | 3 | -0.6741 [-0.7246, -0.5317] | 3 / 0 |
| goofspiel4 | P3 full - P2 ufsp | tail_worst | 3 | -0.3554 [-0.5076, -0.07457] | 3 / 0 |
| goofspiel4 | P3 full - P2 ufsp | at_budget | 3 | -0.6065 [-0.6731, -0.4913] | 3 / 0 |
| goofspiel4 | P3 full - P2 pfsp | tail_mean | 3 | -0.2943 [-0.6651, -0.1105] | 3 / 0 |
| goofspiel4 | P3 full - P2 pfsp | tail_worst | 3 | -0.1846 [-0.3678, 0.2665] | 2 / 1 |
| goofspiel4 | P3 full - P2 pfsp | at_budget | 3 | -0.4378 [-0.599, 0.3335] | 2 / 1 |
| goofspiel4 | P3 full - P2 outer KL | tail_mean | 3 | -0.8249 [-0.8622, -0.7416] | 3 / 0 |
| goofspiel4 | P3 full - P2 outer KL | tail_worst | 3 | -0.3839 [-0.5247, -0.2143] | 3 / 0 |
| goofspiel4 | P3 full - P2 outer KL | at_budget | 3 | -0.6683 [-0.8636, -0.6223] | 3 / 0 |
| goofspiel4 | P3 full - P2 inverse sqrt lr | tail_mean | 3 | -0.3571 [-0.862, -0.07616] | 3 / 0 |
| goofspiel4 | P3 full - P2 inverse sqrt lr | tail_worst | 3 | -0.06946 [-0.2143, -0.02432] | 3 / 0 |
| goofspiel4 | P3 full - P2 inverse sqrt lr | at_budget | 3 | -0.3774 [-0.631, -0.1809] | 3 / 0 |
| goofspiel4 | P3 full - P2 constant entropy 0.01 | tail_mean | 3 | -0.7683 [-0.8622, -0.7415] | 3 / 0 |
| goofspiel4 | P3 full - P2 constant entropy 0.01 | tail_worst | 3 | -0.3699 [-0.4405, -0.2143] | 3 / 0 |
| goofspiel4 | P3 full - P2 constant entropy 0.01 | at_budget | 3 | -0.6542 [-0.7787, -0.6222] | 3 / 0 |
| goofspiel4 | P3 full - P2 constant entropy 0.05 | tail_mean | 3 | -0.6576 [-0.8622, -0.1212] | 3 / 0 |
| goofspiel4 | P3 full - P2 constant entropy 0.05 | tail_worst | 3 | -0.2297 [-0.3905, -0.1302] | 3 / 0 |
| goofspiel4 | P3 full - P2 constant entropy 0.05 | at_budget | 3 | -0.5974 [-0.631, -0.4691] | 3 / 0 |
| goofspiel4 | P3 full - P2 constant entropy 0.1 | tail_mean | 3 | -0.3331 [-0.862, 0.005772] | 2 / 1 |
| goofspiel4 | P3 full - P2 constant entropy 0.1 | tail_worst | 3 | -0.1955 [-0.2897, -0.02653] | 3 / 0 |
| goofspiel4 | P3 full - P2 constant entropy 0.1 | at_budget | 3 | -0.238 [-0.6308, 0.1916] | 2 / 1 |
| goofspiel4 | P3 full - P2 constant entropy 0.2 | tail_mean | 3 | -0.2052 [-0.2672, -0.1734] | 3 / 0 |
| goofspiel4 | P3 full - P2 constant entropy 0.2 | tail_worst | 3 | -0.1052 [-0.1913, 0.1838] | 2 / 1 |
| goofspiel4 | P3 full - P2 constant entropy 0.2 | at_budget | 3 | -0.2187 [-0.3642, -0.1047] | 3 / 0 |
| leduc_poker | P1 unit variance - P1 full | tail_mean | 3 | 0 [0, 0] | 0 / 0 |
| leduc_poker | P1 unit variance - P1 full | tail_worst | 3 | 0 [0, 0] | 0 / 0 |
| leduc_poker | P1 unit variance - P1 full | at_budget | 3 | 0 [0, 0] | 0 / 0 |
| leduc_poker | P1 floor 0.25 - P1 full | tail_mean | 3 | 0.01839 [-0.06321, 0.06961] | 1 / 2 |
| leduc_poker | P1 floor 0.25 - P1 full | tail_worst | 3 | -0.003872 [-0.1079, 0.07853] | 1 / 2 |
| leduc_poker | P1 floor 0.25 - P1 full | at_budget | 3 | 0.0006622 [-0.05346, 0.02074] | 1 / 2 |
| leduc_poker | P1 low entropy - P1 full | tail_mean | 3 | 0.0448 [0.03111, 0.06121] | 0 / 3 |
| leduc_poker | P1 low entropy - P1 full | tail_worst | 3 | 0.04439 [-0.05301, 0.1298] | 1 / 2 |
| leduc_poker | P1 low entropy - P1 full | at_budget | 3 | -0.01235 [-0.02132, 0.002752] | 2 / 1 |
| leduc_poker | P1 constant lr - P1 full | tail_mean | 3 | 0.01869 [-0.1021, 0.09641] | 1 / 2 |
| leduc_poker | P1 constant lr - P1 full | tail_worst | 3 | -0.01074 [-0.2627, 0.09291] | 1 / 2 |
| leduc_poker | P1 constant lr - P1 full | at_budget | 3 | 0.03142 [-0.08178, 0.06724] | 1 / 2 |
| leduc_poker | P1 high lr - P1 full | tail_mean | 3 | 0.158 [0.1161, 0.1726] | 0 / 3 |
| leduc_poker | P1 high lr - P1 full | tail_worst | 3 | 0.2059 [0.09441, 0.2986] | 0 / 3 |
| leduc_poker | P1 high lr - P1 full | at_budget | 3 | 0.1369 [0.1145, 0.2053] | 0 / 3 |
| leduc_poker | P1 one epoch - P1 full | tail_mean | 3 | -0.0475 [-0.06641, -0.00258] | 3 / 0 |
| leduc_poker | P1 one epoch - P1 full | tail_worst | 3 | -0.1161 [-0.2144, -0.06699] | 3 / 0 |
| leduc_poker | P1 one epoch - P1 full | at_budget | 3 | -0.02704 [-0.05627, -0.01873] | 3 / 0 |
| leduc_poker | P1 four epochs - P1 full | tail_mean | 3 | 0.05274 [0.02549, 0.09724] | 0 / 3 |
| leduc_poker | P1 four epochs - P1 full | tail_worst | 3 | 0.04534 [0.01944, 0.08087] | 0 / 3 |
| leduc_poker | P1 four epochs - P1 full | at_budget | 3 | 0.01303 [-0.0406, 0.08282] | 1 / 2 |
| leduc_poker | P1 no KL stop - P1 full | tail_mean | 3 | 0 [0, 0] | 0 / 0 |
| leduc_poker | P1 no KL stop - P1 full | tail_worst | 3 | 0 [0, 0] | 0 / 0 |
| leduc_poker | P1 no KL stop - P1 full | at_budget | 3 | 0 [0, 0] | 0 / 0 |
| leduc_poker | P1 one seat - P1 full | tail_mean | 3 | 0.08239 [0.03623, 0.1276] | 0 / 3 |
| leduc_poker | P1 one seat - P1 full | tail_worst | 3 | 0.01451 [-0.03361, 0.09975] | 1 / 2 |
| leduc_poker | P1 one seat - P1 full | at_budget | 3 | 0.03884 [-0.008598, 0.1351] | 1 / 2 |
| leduc_poker | P1 legacy settings - P1 full | tail_mean | 3 | 0.6146 [0.4182, 0.8664] | 0 / 3 |
| leduc_poker | P1 legacy settings - P1 full | tail_worst | 3 | 0.6436 [0.5386, 1.157] | 0 / 3 |
| leduc_poker | P1 legacy settings - P1 full | at_budget | 3 | 0.6917 [0.6397, 0.859] | 0 / 3 |
| leduc_poker | P3 post probes - P3 full | tail_mean | 3 | 0.02263 [-0.002089, 0.03582] | 1 / 2 |
| leduc_poker | P3 post probes - P3 full | tail_worst | 3 | -0.01175 [-0.01717, -0.002035] | 3 / 0 |
| leduc_poker | P3 post probes - P3 full | at_budget | 3 | -0.01253 [-0.02004, -0.002713] | 3 / 0 |
| leduc_poker | P3 no probes - P3 full | tail_mean | 3 | -0.0461 [-0.07856, -0.009858] | 3 / 0 |
| leduc_poker | P3 no probes - P3 full | tail_worst | 3 | -0.06492 [-0.08865, -0.05762] | 3 / 0 |
| leduc_poker | P3 no probes - P3 full | at_budget | 3 | -0.03893 [-0.05835, 0.04731] | 2 / 1 |
| leduc_poker | P3 exact losses - P3 full | tail_mean | 3 | 0.006578 [-0.04532, 0.03466] | 1 / 2 |
| leduc_poker | P3 exact losses - P3 full | tail_worst | 3 | 0.008504 [-0.02915, 0.05575] | 1 / 2 |
| leduc_poker | P3 exact losses - P3 full | at_budget | 3 | -0.01206 [-0.07672, 0.04226] | 2 / 1 |
| leduc_poker | P3 no oracle - P3 full | tail_mean | 3 | -0.03608 [-0.04845, -0.02889] | 3 / 0 |
| leduc_poker | P3 no oracle - P3 full | tail_worst | 3 | -0.06899 [-0.08537, -0.05983] | 3 / 0 |
| leduc_poker | P3 no oracle - P3 full | at_budget | 3 | 0.01384 [0.004637, 0.02305] | 0 / 3 |
| leduc_poker | P3 long BR - P3 full | tail_mean | 3 | -0.03608 [-0.04845, -0.02889] | 3 / 0 |
| leduc_poker | P3 long BR - P3 full | tail_worst | 3 | -0.06899 [-0.08537, -0.05983] | 3 / 0 |
| leduc_poker | P3 long BR - P3 full | at_budget | 3 | 0.01384 [0.004637, 0.02305] | 0 / 3 |
| leduc_poker | P3 short BR - P3 full | tail_mean | 3 | 0.04527 [0.0348, 0.05923] | 0 / 3 |
| leduc_poker | P3 short BR - P3 full | tail_worst | 3 | -0.007298 [-0.02632, 0.03534] | 2 / 1 |
| leduc_poker | P3 short BR - P3 full | at_budget | 3 | 0.01023 [-0.005409, 0.06231] | 1 / 2 |
| leduc_poker | P3 capacity 16 - P3 full | tail_mean | 3 | 0 [0, 0] | 0 / 0 |
| leduc_poker | P3 capacity 16 - P3 full | tail_worst | 3 | 0 [0, 0] | 0 / 0 |
| leduc_poker | P3 capacity 16 - P3 full | at_budget | 3 | 0 [0, 0] | 0 / 0 |
| leduc_poker | P3 no snapshots - P3 full | tail_mean | 3 | -0.03902 [-0.06116, -0.01961] | 3 / 0 |
| leduc_poker | P3 no snapshots - P3 full | tail_worst | 3 | -0.0751 [-0.1168, -0.03348] | 3 / 0 |
| leduc_poker | P3 no snapshots - P3 full | at_budget | 3 | -0.03444 [-0.04269, -0.003769] | 3 / 0 |
| leduc_poker | P3 normalized field - P3 full | tail_mean | 3 | -0.007566 [-0.03751, 0.005628] | 2 / 1 |
| leduc_poker | P3 normalized field - P3 full | tail_worst | 3 | -0.01092 [-0.01975, 0.004481] | 2 / 1 |
| leduc_poker | P3 normalized field - P3 full | at_budget | 3 | 0.004247 [-0.01965, 0.0109] | 1 / 2 |
| leduc_poker | P3 kappa 8 - P3 full | tail_mean | 3 | 0.02353 [0.004113, 0.0553] | 0 / 3 |
| leduc_poker | P3 kappa 8 - P3 full | tail_worst | 3 | 0.01564 [-0.01386, 0.05921] | 1 / 2 |
| leduc_poker | P3 kappa 8 - P3 full | at_budget | 3 | 0.02687 [0.01639, 0.049] | 0 / 3 |
| leduc_poker | P3 kappa 32 - P3 full | tail_mean | 3 | 0.0007905 [-0.05455, 0.0258] | 1 / 2 |
| leduc_poker | P3 kappa 32 - P3 full | tail_worst | 3 | -0.0274 [-0.06642, -0.01934] | 3 / 0 |
| leduc_poker | P3 kappa 32 - P3 full | at_budget | 3 | 0.02781 [-0.01429, 0.05463] | 1 / 2 |
| leduc_poker | P3 kappa 64 - P3 full | tail_mean | 3 | -0.01976 [-0.03499, 0.02754] | 2 / 1 |
| leduc_poker | P3 kappa 64 - P3 full | tail_worst | 3 | -0.006778 [-0.03485, 0.05027] | 2 / 1 |
| leduc_poker | P3 kappa 64 - P3 full | at_budget | 3 | -0.006353 [-0.01469, 0.03156] | 2 / 1 |
| leduc_poker | P3 probes 16 - P3 full | tail_mean | 3 | -0.03801 [-0.04759, -0.02576] | 3 / 0 |
| leduc_poker | P3 probes 16 - P3 full | tail_worst | 3 | -0.04598 [-0.06461, -0.02223] | 3 / 0 |
| leduc_poker | P3 probes 16 - P3 full | at_budget | 3 | -0.02113 [-0.03536, 0.04504] | 2 / 1 |
| leduc_poker | P3 probes 32 - P3 full | tail_mean | 3 | -0.009363 [-0.0404, 0.02798] | 2 / 1 |
| leduc_poker | P3 probes 32 - P3 full | tail_worst | 3 | -0.04004 [-0.07516, -0.02739] | 3 / 0 |
| leduc_poker | P3 probes 32 - P3 full | at_budget | 3 | 0.04607 [0.04307, 0.04838] | 0 / 3 |
| leduc_poker | P3 c 1.5 - P3 full | tail_mean | 3 | 0.01338 [-0.06979, 0.03762] | 1 / 2 |
| leduc_poker | P3 c 1.5 - P3 full | tail_worst | 3 | -0.007572 [-0.02546, 0.00693] | 2 / 1 |
| leduc_poker | P3 c 1.5 - P3 full | at_budget | 3 | -0.005329 [-0.06216, 0.01554] | 1 / 2 |
| leduc_poker | P3 c 7.5 - P3 full | tail_mean | 3 | 0.1665 [0.1463, 0.1741] | 0 / 3 |
| leduc_poker | P3 c 7.5 - P3 full | tail_worst | 3 | 0.1167 [0.08828, 0.1452] | 0 / 3 |
| leduc_poker | P3 c 7.5 - P3 full | at_budget | 3 | 0.1304 [0.1123, 0.1612] | 0 / 3 |
| leduc_poker | P3 no snapshots + probes 16 - P3 full | tail_mean | 3 | -0.0482 [-0.05716, -0.03796] | 3 / 0 |
| leduc_poker | P3 no snapshots + probes 16 - P3 full | tail_worst | 3 | -0.0751 [-0.1168, -0.03348] | 3 / 0 |
| leduc_poker | P3 no snapshots + probes 16 - P3 full | at_budget | 3 | -0.01031 [-0.04399, 0.01159] | 2 / 1 |
| leduc_poker | P3 no snapshots + probes 16 - P3 no snapshots | tail_mean | 3 | -0.003898 [-0.02891, 0.004001] | 1 / 2 |
| leduc_poker | P3 no snapshots + probes 16 - P3 no snapshots | tail_worst | 3 | 0 [0, 0] | 0 / 0 |
| leduc_poker | P3 no snapshots + probes 16 - P3 no snapshots | at_budget | 3 | 0.005996 [-0.003947, 0.05429] | 2 / 1 |
| leduc_poker | P3 no snapshots + probes 16 - P3 probes 16 | tail_mean | 3 | -0.01005 [-0.02277, 0.0007173] | 2 / 1 |
| leduc_poker | P3 no snapshots + probes 16 - P3 probes 16 | tail_worst | 3 | -0.02083 [-0.06954, -0.01047] | 3 / 0 |
| leduc_poker | P3 no snapshots + probes 16 - P3 probes 16 | at_budget | 3 | -0.007489 [-0.0524, 0.04696] | 2 / 1 |
| leduc_poker | P3 full - P2 selfplay | tail_mean | 3 | 0.1584 [0.1545, 0.1752] | 0 / 3 |
| leduc_poker | P3 full - P2 selfplay | tail_worst | 3 | 0.405 [0.3435, 0.4376] | 0 / 3 |
| leduc_poker | P3 full - P2 selfplay | at_budget | 3 | 0.116 [0.1027, 0.1456] | 0 / 3 |
| leduc_poker | P3 full - P2 rnad | tail_mean | 3 | 0.08112 [0.05575, 0.0948] | 0 / 3 |
| leduc_poker | P3 full - P2 rnad | tail_worst | 3 | 0.176 [0.1266, 0.2404] | 0 / 3 |
| leduc_poker | P3 full - P2 rnad | at_budget | 3 | 0.02072 [0.0008409, 0.07497] | 0 / 3 |
| leduc_poker | P3 full - P2 mmd | tail_mean | 3 | 0.1605 [0.139, 0.1683] | 0 / 3 |
| leduc_poker | P3 full - P2 mmd | tail_worst | 3 | 0.3942 [0.3253, 0.4121] | 0 / 3 |
| leduc_poker | P3 full - P2 mmd | at_budget | 3 | 0.06895 [0.02494, 0.09809] | 0 / 3 |
| leduc_poker | P3 full - P2 emag | tail_mean | 3 | 0.1403 [0.1349, 0.147] | 0 / 3 |
| leduc_poker | P3 full - P2 emag | tail_worst | 3 | 0.2373 [0.1715, 0.2793] | 0 / 3 |
| leduc_poker | P3 full - P2 emag | at_budget | 3 | 0.1249 [0.06876, 0.1669] | 0 / 3 |
| leduc_poker | P3 full - P2 ufsp | tail_mean | 3 | -0.1286 [-0.2157, -0.09392] | 3 / 0 |
| leduc_poker | P3 full - P2 ufsp | tail_worst | 3 | -0.1804 [-0.2826, -0.1593] | 3 / 0 |
| leduc_poker | P3 full - P2 ufsp | at_budget | 3 | -0.07689 [-0.137, -0.0582] | 3 / 0 |
| leduc_poker | P3 full - P2 pfsp | tail_mean | 3 | -0.1533 [-0.1929, -0.08791] | 3 / 0 |
| leduc_poker | P3 full - P2 pfsp | tail_worst | 3 | -0.1555 [-0.1759, -0.1359] | 3 / 0 |
| leduc_poker | P3 full - P2 pfsp | at_budget | 3 | -0.09551 [-0.1469, 0.01493] | 2 / 1 |
| leduc_poker | P3 full - P2 outer KL | tail_mean | 3 | 0.1586 [0.154, 0.1598] | 0 / 3 |
| leduc_poker | P3 full - P2 outer KL | tail_worst | 3 | 0.4051 [0.4011, 0.4196] | 0 / 3 |
| leduc_poker | P3 full - P2 outer KL | at_budget | 3 | 0.1291 [0.1063, 0.1487] | 0 / 3 |
| leduc_poker | P3 full - P2 inverse sqrt lr | tail_mean | 3 | -0.226 [-0.307, -0.1816] | 3 / 0 |
| leduc_poker | P3 full - P2 inverse sqrt lr | tail_worst | 3 | -0.1226 [-0.2024, -0.07419] | 3 / 0 |
| leduc_poker | P3 full - P2 inverse sqrt lr | at_budget | 3 | -0.223 [-0.2572, -0.1752] | 3 / 0 |
| leduc_poker | P3 full - P2 constant entropy 0.01 | tail_mean | 3 | -0.2129 [-0.2875, -0.1918] | 3 / 0 |
| leduc_poker | P3 full - P2 constant entropy 0.01 | tail_worst | 3 | 0.1245 [0.0846, 0.1503] | 0 / 3 |
| leduc_poker | P3 full - P2 constant entropy 0.01 | at_budget | 3 | -0.2959 [-0.316, -0.2773] | 3 / 0 |
| leduc_poker | P3 full - P2 constant entropy 0.05 | tail_mean | 3 | -0.04697 [-0.08428, -0.02501] | 3 / 0 |
| leduc_poker | P3 full - P2 constant entropy 0.05 | tail_worst | 3 | 0.1661 [0.1529, 0.17] | 0 / 3 |
| leduc_poker | P3 full - P2 constant entropy 0.05 | at_budget | 3 | -0.141 [-0.1613, -0.1257] | 3 / 0 |
| leduc_poker | P3 full - P2 constant entropy 0.1 | tail_mean | 3 | 0.06821 [0.05323, 0.0824] | 0 / 3 |
| leduc_poker | P3 full - P2 constant entropy 0.1 | tail_worst | 3 | 0.1808 [0.1411, 0.2031] | 0 / 3 |
| leduc_poker | P3 full - P2 constant entropy 0.1 | at_budget | 3 | 0.0182 [-0.0182, 0.04589] | 1 / 2 |
| leduc_poker | P3 full - P2 constant entropy 0.2 | tail_mean | 3 | 0.07556 [0.04655, 0.1048] | 0 / 3 |
| leduc_poker | P3 full - P2 constant entropy 0.2 | tail_worst | 3 | 0.1545 [0.136, 0.1748] | 0 / 3 |
| leduc_poker | P3 full - P2 constant entropy 0.2 | at_budget | 3 | 0.05334 [0.02083, 0.1058] | 0 / 3 |

## oracle 下界校验

入池 297 次；95% 下界高于真实 exploitability 的次数 0（期望约 5% 以内）；下界为正（给出非平凡证据）的次数 131。

## P3 历史快照与探测预算

P3 的原参照组（full）保留两个历史快照，每批探测 64 局。A 取消快照，B 将探测减至 16 局，C 同时应用两项改动。
四组均固定 κ=16。只列出四组齐全的种子。正式 CoDA-R 采用 A 组（no snapshots）。
前四个数值为末段平均 Expl。交互差为 (C − B) − (A − full)，负值表示减少探测后取消快照更有利。
最后两列依次给出 A 相对 full、C 相对 B 的实际局数变化。空池时跳过探测。

|游戏|种子|full|A|B|C|交互差|节省探测局数|增加训练局数|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|goofspiel4|910|0.1635|0.1273|0.1858|0.1555|+0.005986|6144 / 1536|6144 / 1536|
|goofspiel4|911|0.1377|0.1685|0.1178|0.3066|+0.158|6144 / 1536|6144 / 1536|
|goofspiel4|912|0.2583|0.174|0.2198|0.2144|+0.07895|6144 / 1536|6144 / 1536|
|leduc_poker|910|0.6614|0.6002|0.6138|0.6042|+0.05159|14336 / 3584|14336 / 3584|
|leduc_poker|911|0.6425|0.6042|0.6039|0.6046|+0.03906|14336 / 3584|14336 / 3584|
|leduc_poker|912|0.6514|0.6318|0.6256|0.6028|-0.003156|14336 / 3584|14336 / 3584|

## 训练诊断

|Game|Arm|Δ expl at end|adv std|floor hit|update KL|clip|grad cosine|probe share|
|---|---|---:|---:|---:|---:|---:|---:|---:|
|goofspiel4|P1 constant lr|0.2441|0.00531|100.0%|5.48e-06|3.98e-05|0.13|0.0%|
|goofspiel4|P1 floor 0.25|0.04976|0.00635|100.0%|3.74e-06|3.14e-05|0.163|0.0%|
|goofspiel4|P1 four epochs|0.1917|0.0059|100.0%|1.13e-05|0.000106|0.108|0.0%|
|goofspiel4|P1 full|0.1047|0.00557|100.0%|3.49e-06|3.05e-05|0.145|0.0%|
|goofspiel4|P1 high lr|0.4367|0.00539|100.0%|2.4e-05|7.12e-05|0.142|0.0%|
|goofspiel4|P1 legacy settings|0.4773|0.00823|0.0%|0.00124|0.00114|0.108|0.0%|
|goofspiel4|P1 low entropy|0.2367|0.00388|100.0%|1.46e-06|2.37e-05|0.122|0.0%|
|goofspiel4|P1 no KL stop|0.1047|0.00557|100.0%|3.49e-06|3.05e-05|0.145|0.0%|
|goofspiel4|P1 one epoch|0.1237|0.00479|100.0%|2.44e-07|0|0.154|0.0%|
|goofspiel4|P1 one seat|0.04906|0.00851|100.0%|4.27e-06|5.09e-05|0.0988|0.0%|
|goofspiel4|P1 unit variance|0.2236|0.00595|0.0%|3.24e-05|5e-05|0.132|0.0%|
|goofspiel4|P2 constant entropy 0.01|0.2205|0.0294|92.5%|0.000115|0.000128|-0.00183|0.0%|
|goofspiel4|P2 constant entropy 0.05|0.1169|0.0359|90.2%|0.000119|0.000167|-0.00123|0.0%|
|goofspiel4|P2 constant entropy 0.1|-0.228|0.0458|86.7%|0.000133|0.000204|0.00638|0.0%|
|goofspiel4|P2 constant entropy 0.2|-0.2302|0.0836|73.6%|0.000273|0.000548|-0.0111|0.0%|
|goofspiel4|P2 emag|0.2488|0.0283|92.9%|0.000123|0.000182|0.00635|0.0%|
|goofspiel4|P2 inverse sqrt lr|-0.06515|0.0466|86.6%|0.000111|0.000124|-0.00229|0.0%|
|goofspiel4|P2 mmd|0.2488|0.0258|93.5%|0.000143|0.000243|0.00362|0.0%|
|goofspiel4|P2 outer KL|0.2488|0.0278|92.9%|0.000123|0.000178|0.00782|0.0%|
|goofspiel4|P2 pfsp|-0.1715|0.158|17.2%|0.000992|0.00378|-0.00111|11.5%|
|goofspiel4|P2 rnad|-0.2832|0.0459|86.5%|0.000133|0.000211|0.0102|0.0%|
|goofspiel4|P2 selfplay|0.2488|0.0258|93.5%|0.000144|0.00025|0.00798|0.0%|
|goofspiel4|P2 ufsp|0.1375|0.191|1.1%|0.00049|0.00149|-0.00403|11.5%|
|goofspiel4|P3 c 1.5|-0.4521|0.0707|79.5%|0.000468|0.00139|0.00137|11.5%|
|goofspiel4|P3 c 7.5|-0.4003|0.0919|70.0%|0.00186|0.00641|0.00285|11.5%|
|goofspiel4|P3 capacity 16|-0.4568|0.0724|76.5%|0.000837|0.00259|0.00344|11.5%|
|goofspiel4|P3 exact losses|-0.4905|0.0681|77.8%|0.000517|0.00119|0.00665|11.5%|
|goofspiel4|P3 full|-0.4568|0.0724|76.5%|0.000837|0.00259|0.00344|11.5%|
|goofspiel4|P3 kappa 32|-0.5896|0.0744|74.4%|0.000903|0.00297|0.00697|11.5%|
|goofspiel4|P3 kappa 64|-0.561|0.0626|81.8%|0.000377|0.00124|0.000432|11.5%|
|goofspiel4|P3 kappa 8|-0.5137|0.0814|73.0%|0.00108|0.00348|0.00149|11.5%|
|goofspiel4|P3 long BR|-0.1897|0.0633|81.1%|0.000723|0.0019|-0.00187|11.5%|
|goofspiel4|P3 no oracle|-0.2239|0.0443|86.7%|0.000132|0.000216|-0.000955|12.5%|
|goofspiel4|P3 no probes|-0.5156|0.0801|72.4%|0.00141|0.00489|0.00715|0.0%|
|goofspiel4|P3 no snapshots|-0.5749|0.0806|73.0%|0.00103|0.00334|0.00623|9.1%|
|goofspiel4|P3 no snapshots + probes 16|-0.5116|0.0788|73.8%|0.000999|0.00352|0.00637|2.3%|
|goofspiel4|P3 normalized field|-0.5245|0.0708|78.9%|0.000642|0.00186|0.0076|11.5%|
|goofspiel4|P3 post probes|-0.52|0.0699|80.0%|0.000852|0.00263|0.00683|11.5%|
|goofspiel4|P3 probes 16|-0.6508|0.0754|73.5%|0.000975|0.00351|-0.00233|2.9%|
|goofspiel4|P3 probes 32|-0.5656|0.0689|78.2%|0.00072|0.00237|0.00539|5.7%|
|goofspiel4|P3 short BR|-0.6061|0.0655|79.3%|0.000468|0.00157|0.00228|11.3%|
|leduc_poker|P1 constant lr|0.1448|0.128|0.0%|0.00217|0.00426|0.0517|0.0%|
|leduc_poker|P1 floor 0.25|0.1249|0.132|100.0%|0.00118|0.00151|0.0618|0.0%|
|leduc_poker|P1 four epochs|0.1498|0.129|0.0%|0.00244|0.0111|0.0566|0.0%|
|leduc_poker|P1 full|0.1328|0.131|0.0%|0.00108|0.00148|0.0587|0.0%|
|leduc_poker|P1 high lr|0.2812|0.129|0.0%|0.00404|0.0176|0.0495|0.0%|
|leduc_poker|P1 legacy settings|0.8533|0.129|0.0%|0.00966|0.0615|0.0481|0.0%|
|leduc_poker|P1 low entropy|0.1219|0.127|0.0%|0.00101|0.0011|0.0604|0.0%|
|leduc_poker|P1 no KL stop|0.1328|0.131|0.0%|0.00108|0.00148|0.0587|0.0%|
|leduc_poker|P1 one epoch|0.1005|0.128|0.0%|0.000215|3.53e-05|0.0613|0.0%|
|leduc_poker|P1 one seat|0.1838|0.131|0.0%|0.00118|0.00238|0.0563|0.0%|
|leduc_poker|P1 unit variance|0.1328|0.131|0.0%|0.00108|0.00148|0.0587|0.0%|
|leduc_poker|P2 constant entropy 0.01|-1.518|0.203|0.0%|0.000464|0.000228|0.0636|0.0%|
|leduc_poker|P2 constant entropy 0.05|-1.672|0.197|0.0%|0.000491|0.000104|0.073|0.0%|
|leduc_poker|P2 constant entropy 0.1|-1.83|0.196|0.0%|0.000463|8.19e-05|0.0834|0.0%|
|leduc_poker|P2 constant entropy 0.2|-1.873|0.196|0.0%|0.000304|1.43e-05|0.0937|0.0%|
|leduc_poker|P2 emag|-1.936|0.192|0.0%|0.000335|2.36e-05|0.0796|0.0%|
|leduc_poker|P2 inverse sqrt lr|-1.595|0.21|0.0%|6.97e-05|0|0.0674|0.0%|
|leduc_poker|P2 mmd|-1.88|0.185|0.0%|0.000392|4.71e-05|0.0761|0.0%|
|leduc_poker|P2 outer KL|-1.943|0.186|0.0%|0.000406|4.44e-05|0.0745|0.0%|
|leduc_poker|P2 pfsp|-1.734|0.211|0.0%|0.000269|1.32e-05|0.0759|11.8%|
|leduc_poker|P2 rnad|-1.844|0.193|0.0%|0.000471|8.13e-05|0.0829|0.0%|
|leduc_poker|P2 selfplay|-1.935|0.184|0.0%|0.000392|3.12e-05|0.0799|0.0%|
|leduc_poker|P2 ufsp|-1.727|0.214|0.0%|0.000241|4.7e-06|0.0733|11.8%|
|leduc_poker|P3 c 1.5|-1.829|0.203|0.0%|0.000299|2.26e-05|0.0804|11.8%|
|leduc_poker|P3 c 7.5|-1.681|0.209|0.0%|0.000242|2.42e-05|0.0693|11.8%|
|leduc_poker|P3 capacity 16|-1.814|0.202|0.0%|0.00028|2.15e-05|0.0719|11.8%|
|leduc_poker|P3 exact losses|-1.829|0.205|0.0%|0.00029|1.49e-05|0.0828|11.8%|
|leduc_poker|P3 full|-1.814|0.202|0.0%|0.00028|2.15e-05|0.0719|11.8%|
|leduc_poker|P3 kappa 32|-1.79|0.199|0.0%|0.000299|1.96e-05|0.0767|11.8%|
|leduc_poker|P3 kappa 64|-1.813|0.203|0.0%|0.00031|1.95e-05|0.0802|11.8%|
|leduc_poker|P3 kappa 8|-1.785|0.204|0.0%|0.000276|1.33e-05|0.0776|11.8%|
|leduc_poker|P3 long BR|-1.801|0.2|0.0%|0.000312|2.59e-05|0.0731|12.5%|
|leduc_poker|P3 no oracle|-1.801|0.2|0.0%|0.000312|2.59e-05|0.0731|12.5%|
|leduc_poker|P3 no probes|-1.837|0.198|0.0%|0.000412|6.53e-05|0.0759|0.0%|
|leduc_poker|P3 no snapshots|-1.843|0.198|0.0%|0.000354|2.54e-05|0.0806|6.3%|
|leduc_poker|P3 no snapshots + probes 16|-1.828|0.197|0.0%|0.000426|5.12e-05|0.0847|1.6%|
|leduc_poker|P3 normalized field|-1.815|0.203|0.0%|0.00028|2.2e-05|0.0798|11.8%|
|leduc_poker|P3 post probes|-1.826|0.205|0.0%|0.000299|1.15e-05|0.0789|11.8%|
|leduc_poker|P3 probes 16|-1.823|0.199|0.0%|0.000394|6.06e-05|0.076|2.9%|
|leduc_poker|P3 probes 32|-1.769|0.198|0.0%|0.000407|4.98e-05|0.08|5.9%|
|leduc_poker|P3 short BR|-1.795|0.202|0.0%|0.000312|2.65e-05|0.0689|11.4%|