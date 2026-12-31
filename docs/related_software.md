# Related software

Public repositories that implement or simulate over-the-air computation (AirComp) or over-the-air
federated learning (OTA-FL), found on GitHub on 30 December 2026.

## How the list was made

The GitHub repository search was run with the terms below. `readme` means that README files were
searched as well as names, descriptions and topics.

| search term | fields | repositories |
|---|---|---|
| `"over-the-air computation"` | name, description, topics, readme | 99 |
| `aircomp` | name, description, topics | 372 |
| `OTA-FL` | name, description, topics | 270 |
| `"over-the-air" "federated learning"` | name, description, topics | 21 |
| `"analog aggregation" federated` | name, description, topics, readme | 22 |
| `"over-the-air aggregation"` | name, description, topics, readme | 38 |
| `"air computation"` | name, description, topics | 45 |
| `"over-the-air federated"` | name, description, topics, readme | 65 |

GitHub returns at most 100 results per page, and the first page of each search was screened. The links in
[awesome-over-the-air-computation](https://github.com/selimfirat/awesome-over-the-air-computation) were added. A
repository was kept when its description, topics or README mentioned AirComp, OTA-FL or analog
aggregation and it contained code for it. Paper lists, copies, repositories without code and unrelated
projects (air compressors, firmware updates, airlines) were left out.

**77 repositories remained.** 29 state a licence, 18 contain at least one test file and 6 can be installed as a package.

The last column was filled by searching each repository's Python, MATLAB and notebook files for attack-related
terms and reading the files that matched. No repository was found with pilot spoofing by a participating
device or with transmission above the device's power limit. The search can miss code that uses other words.

## Repositories

| repository | language | licence | installable | test files | attacks |
|---|---|---|---|---|---|
| [abraheemrashid99-sys/Momento](https://github.com/abraheemrashid99-sys/Momento) | Python | none stated | yes | 1 | backdoor and momentum-poisoning attacks under a power cap, several defences |
| [alphansahin/Over-the-Air-Computation](https://github.com/alphansahin/Over-the-Air-Computation) | VHDL | none stated | no | 5 | - |
| [amir-ndr/FLSIM](https://github.com/amir-ndr/FLSIM) | Python | none stated | yes | 5 | - |
| [amir-ndr/SAOTA_V1](https://github.com/amir-ndr/SAOTA_V1) | Python | none stated | no | 0 | - |
| [auto-Dog/MOAC_deep](https://github.com/auto-Dog/MOAC_deep) | Jupyter Notebook | MIT | no | 0 | - |
| [beneregine/heterogeneous-gnn-ris](https://github.com/beneregine/heterogeneous-gnn-ris) | Python | MIT | no | 0 | - |
| [Cynosure700/AirComp](https://github.com/Cynosure700/AirComp) | Python | none stated | no | 0 | - |
| [debachaks/Distributed-Power-Control-and-Optimal-Denoising-for-OTA-Networks](https://github.com/debachaks/Distributed-Power-Control-and-Optimal-Denoising-for-OTA-Networks) | Jupyter Notebook | none stated | no | 1 | - |
| [debashriroy/AirFC](https://github.com/debashriroy/AirFC) | Python | MIT | no | 1 | - |
| [dhruvaggarwal419/ieee-cl-ota-fl-norm-coupled-truncation](https://github.com/dhruvaggarwal419/ieee-cl-ota-fl-norm-coupled-truncation) | Python | MIT | no | 0 | - |
| [dhyey-dumasia/RIS-Assisted-Wireless-Federated-Learning](https://github.com/dhyey-dumasia/RIS-Assisted-Wireless-Federated-Learning) | Python | MIT | no | 0 | - |
| [dingzhuwen/ISCC-Based-Online-Federated-Learning-With-Limited-Cache-in-OFDM-Systems](https://github.com/dingzhuwen/ISCC-Based-Online-Federated-Learning-With-Limited-Cache-in-OFDM-Systems) | Python | none stated | no | 0 | - |
| [Diptesh2003/Adaptive-Gradient-Quantization-OTA-FL](https://github.com/Diptesh2003/Adaptive-Gradient-Quantization-OTA-FL) | Python | none stated | no | 0 | - |
| [faezemoradik/AdaScale-Privacy-Enhancement-in-OTA-FL](https://github.com/faezemoradik/AdaScale-Privacy-Enhancement-in-OTA-FL) | Python | none stated | no | 0 | - |
| [faezemoradik/Power-Efficient-Over-the-Air-FL](https://github.com/faezemoradik/Power-Efficient-Over-the-Air-FL) | Python | MIT | no | 0 | - |
| [fannyynyberg/Federated-Learning-and-Over-the-Air-Computation](https://github.com/fannyynyberg/Federated-Learning-and-Over-the-Air-Computation) | Python | none stated | no | 0 | - |
| [FL-HAR/PerSOTA-FL-A-ROBUST-TO-NOISE-PERSONALIZED-OTA-FL-FOR-HAR](https://github.com/FL-HAR/PerSOTA-FL-A-ROBUST-TO-NOISE-PERSONALIZED-OTA-FL-FOR-HAR) | Python | none stated | no | 0 | - |
| [genesys-neu/OTA-FL-Testbed](https://github.com/genesys-neu/OTA-FL-Testbed) | Python | none stated | no | 2 | - |
| [Golden-Slumber/AirFL-2nd](https://github.com/Golden-Slumber/AirFL-2nd) | Python | MIT | no | 0 | - |
| [goldenBill/Byzantine_AirComp](https://github.com/goldenBill/Byzantine_AirComp) | Jupyter Notebook | MIT | no | 0 | payload attacks, geometric median |
| [henrikhellstrom93/AirReComp](https://github.com/henrikhellstrom93/AirReComp) | MATLAB | none stated | no | 0 | - |
| [henrikhellstrom93/CoMAC-FL](https://github.com/henrikhellstrom93/CoMAC-FL) | Jupyter Notebook | none stated | no | 0 | - |
| [henrikhellstrom93/FilterAirComp](https://github.com/henrikhellstrom93/FilterAirComp) | MATLAB | none stated | no | 0 | - |
| [hku-icl/MisAlignedOAC](https://github.com/hku-icl/MisAlignedOAC) | Python | MIT | no | 0 | - |
| [huynhv/aircomp_estimation](https://github.com/huynhv/aircomp_estimation) | MATLAB | none stated | no | 0 | - |
| [Hwanjin09031/function-aligned-ris-otafl-reproduction](https://github.com/Hwanjin09031/function-aligned-ris-otafl-reproduction) | Python | none stated | no | 1 | - |
| [ipc-lab/collaborative-inference-oac](https://github.com/ipc-lab/collaborative-inference-oac) | Python | none stated | no | 0 | - |
| [jiayu-mao/ROAR-Fed](https://github.com/jiayu-mao/ROAR-Fed) | Python | none stated | no | 0 | - |
| [Jingyang-Zhu/AirFL](https://github.com/Jingyang-Zhu/AirFL) | Python | none stated | no | 0 | - |
| [Karry-Xu/OTAFE](https://github.com/Karry-Xu/OTAFE) | Python | GPL-3.0 | no | 0 | - |
| [Kimjojojojojo/DigitalOAC_bit_slicing_Liu_2025](https://github.com/Kimjojojojojo/DigitalOAC_bit_slicing_Liu_2025) | Python | none stated | no | 0 | - |
| [Kimjojojojojo/FL_digitalOAC_Zhu_2021](https://github.com/Kimjojojojojo/FL_digitalOAC_Zhu_2021) | Python | none stated | no | 0 | - |
| [LE-VAI/rf-compute](https://github.com/LE-VAI/rf-compute) | Python | MIT | yes | 7 | - |
| [liqiao19/MD-AirComp](https://github.com/liqiao19/MD-AirComp) | Python | MIT | no | 0 | - |
| [liuhang1994/RIS-FL](https://github.com/liuhang1994/RIS-FL) | Python | MIT | no | 0 | - |
| [manyouma/PyAirComp](https://github.com/manyouma/PyAirComp) | Python | MIT | no | 0 | - |
| [mgkagk01/PolarAir-ITW2023](https://github.com/mgkagk01/PolarAir-ITW2023) | Python | MIT | no | 0 | - |
| [mihiit/fluidantenna_aircomputation](https://github.com/mihiit/fluidantenna_aircomputation) | Python | none stated | no | 5 | - |
| [Minsik-K/User-Selection-for-Over-the-Air-Federated-Learning](https://github.com/Minsik-K/User-Selection-for-Over-the-Air-Federated-Learning) | MATLAB | none stated | no | 0 | - |
| [mohamaddib147/Secure-Over-the-Air-Computation-using-Zero-Forced-Artificial-Noise](https://github.com/mohamaddib147/Secure-Over-the-Air-Computation-using-Zero-Forced-Artificial-Noise) | Python | none stated | no | 0 | passive eavesdropper |
| [moorecarter/Over-the-Air-Computation-for-Federated-Learning](https://github.com/moorecarter/Over-the-Air-Computation-for-Federated-Learning) | Python | none stated | yes | 1 | - |
| [MYFan666/One-Bit-AirFL](https://github.com/MYFan666/One-Bit-AirFL) | Python | none stated | no | 0 | - |
| [okumuskaan/ufl_tuma](https://github.com/okumuskaan/ufl_tuma) | Python | none stated | no | 0 | - |
| [PengYicd/ICC-CSS](https://github.com/PengYicd/ICC-CSS) | Python | none stated | no | 1 | - |
| [Phoenix-Shen/DLLR-OA](https://github.com/Phoenix-Shen/DLLR-OA) | Jupyter Notebook | MIT | no | 0 | - |
| [Promissa/st4001_project](https://github.com/Promissa/st4001_project) | Python | none stated | yes | 2 | - |
| [QXiong77/AirCompthesis](https://github.com/QXiong77/AirCompthesis) | Python | none stated | no | 1 | - |
| [rajarajanponraj/AROTA-FL](https://github.com/rajarajanponraj/AROTA-FL) | TeX | none stated | no | 10 | - |
| [ramshi236/Accelerated-Federated-Learning-Over-MAC-in-Heterogeneous-Networks](https://github.com/ramshi236/Accelerated-Federated-Learning-Over-MAC-in-Heterogeneous-Networks) | Python | GPL-3.0 | no | 0 | - |
| [Riko-Neko/gru-meta-aircomp-fl](https://github.com/Riko-Neko/gru-meta-aircomp-fl) | Python | MIT | no | 0 | - |
| [robertapassarelli/OTA-FL](https://github.com/robertapassarelli/OTA-FL) | Jupyter Notebook | none stated | no | 0 | - |
| [ruoquecheng-eng/CommLab](https://github.com/ruoquecheng-eng/CommLab) | Python | MIT | yes | 44 | Byzantine clients in a separate digital experiment |
| [sadiamimi/otfl_indoor_ota](https://github.com/sadiamimi/otfl_indoor_ota) | Python | none stated | no | 0 | - |
| [SaeedRazavikia/SumComp-Coding-for-Digital-OAC](https://github.com/SaeedRazavikia/SumComp-Coding-for-Digital-OAC) | Jupyter Notebook | CC0-1.0 | no | 0 | - |
| [sai3906/thesis_work](https://github.com/sai3906/thesis_work) | Jupyter Notebook | none stated | no | 0 | - |
| [selimfirat/oac-based-private-ensembles](https://github.com/selimfirat/oac-based-private-ensembles) | Python | none stated | no | 0 | - |
| [seyaa90/airfl-spm-simulation-code](https://github.com/seyaa90/airfl-spm-simulation-code) | Python | MIT | no | 0 | - |
| [Sijing129/ISCC-FL](https://github.com/Sijing129/ISCC-FL) | Python | none stated | no | 0 | - |
| [SimoneFiorellino/AirTNN](https://github.com/SimoneFiorellino/AirTNN) | Python | none stated | no | 0 | - |
| [sukiiiKotori/OTA-FL](https://github.com/sukiiiKotori/OTA-FL) | Python | MIT | no | 7 | - |
| [Tarangsr/ota_quantized_neural_networks](https://github.com/Tarangsr/ota_quantized_neural_networks) | Jupyter Notebook | none stated | no | 0 | - |
| [tclin0122/AirComp_fw](https://github.com/tclin0122/AirComp_fw) | Shell | none stated | no | 0 | - |
| [tclin0122/AirComp_simulation](https://github.com/tclin0122/AirComp_simulation) | Python | none stated | no | 0 | - |
| [tonytarizzo/AMP-DA-Net](https://github.com/tonytarizzo/AMP-DA-Net) | Python | MIT | no | 1 | - |
| [x1988/FedSAC-for-byzantine-resilient-AirFL](https://github.com/x1988/FedSAC-for-byzantine-resilient-AirFL) | Python | none stated | no | 0 | payload and label attacks |
| [xiangyu-zhong/UAVFL](https://github.com/xiangyu-zhong/UAVFL) | Python | none stated | no | 0 | - |
| [yikesongcai/Sketched-AirDefense](https://github.com/yikesongcai/Sketched-AirDefense) | Python | none stated | no | 0 | payload, label and adaptive attacks (derived from FedSAC) |
| [Yoontae-Lee/FEAC](https://github.com/Yoontae-Lee/FEAC) | Python | none stated | no | 0 | - |
| [YuLong4/GNN-AirComp-RIS](https://github.com/YuLong4/GNN-AirComp-RIS) | Jupyter Notebook | none stated | no | 0 | - |
| [yuvrajn05/Federated-Learning-over-Practical-Wireless-Channels](https://github.com/yuvrajn05/Federated-Learning-over-Practical-Wireless-Channels) | Jupyter Notebook | none stated | no | 0 | - |
| [Yzy000000/ris-fl-td3](https://github.com/Yzy000000/ris-fl-td3) | Python | MIT | no | 1 | passive eavesdropper (secrecy rate) |
| [zavareh1/REED](https://github.com/zavareh1/REED) | Python | none stated | no | 0 | - |
| [zavareh1/SCENE_OTA_FD](https://github.com/zavareh1/SCENE_OTA_FD) | Python | MIT | no | 0 | - |
| [zheng977/Practical-RIS-Dual-Loop-Opt](https://github.com/zheng977/Practical-RIS-Dual-Loop-Opt) | PostScript | MIT | no | 0 | - |
| [zhlinup/Relay-FL](https://github.com/zhlinup/Relay-FL) | Python | MIT | no | 0 | - |
| [zr0212-boom/aircomp-softmax](https://github.com/zr0212-boom/aircomp-softmax) | Python | MIT | no | 0 | - |
| [zwxtime/GA-AirComp-Optimizer](https://github.com/zwxtime/GA-AirComp-Optimizer) | PostScript | MIT | no | 0 | - |

## Examined and left out

| repository | reason |
|---|---|
| CircuitDesign1189/aircomp | semantic communication between language-model agents |
| Anamort/AirCompSim | air computing with unmanned aerial vehicles, not over-the-air computation |
| Creepersheep/CarlaFLCAV | federated driving simulator, no over-the-air aggregation |
| Chawaissalman/aircomp | air compressor calculator |
| SaeedRazavikia/Rigidity-and-Limits-of-Continuous-Encoders | formal proofs, no simulation |
| BornHater/One-bit-over-the-air-computation | no code |
| hku-icl/BayesianOTA | no code |
| mfkiwl/FEELwithSDRs | copy of alphansahin/Over-the-Air-Computation |
| Yzy000000/Demo | earlier copy of Yzy000000/ris-fl-td3 |
| SSG2019/SCA-based-Algorithm | copy of hku-icl/MisAlignedOAC |
| pourya-b/FLDigitalComm | digital links only |
