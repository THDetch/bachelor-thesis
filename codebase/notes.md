(pytorch-img2img) dll1801@DEGGS111PC16:~/mdpi_manuscript/code/bachelor-thesis/codebase$ python scene_diagnostics.py 
=== test: per scene, L1 over all bands (seed means), sorted by where L1-only loses most to the per-season baseline ===
scene                      seas      n  NDWI>0  vis DN    base  L1-only   A3-g3  skill
ROIs2017_winter_69         winter  163    0.5%    1064  0.0316   0.1048  0.1014  -2.32
ROIs1158_spring_26         spring  132   54.0%    7434  0.7822   0.8174  0.8213  -0.04  <- bright
ROIs1970_fall_57           fall     85    5.9%     926  0.0700   0.1160  0.1142  -0.66
ROIs1970_fall_19           fall     76    0.2%     961  0.0371   0.0852  0.0894  -1.29
ROIs1970_fall_35           fall     89    0.0%     891  0.0434   0.0604  0.0672  -0.39
ROIs1868_summer_29         summer  109    0.1%     765  0.0596   0.0697  0.0759  -0.17
ROIs1868_summer_143        summer  112    0.8%    1115  0.0621   0.0710  0.0766  -0.14
ROIs1868_summer_102        summer   91    0.1%     963  0.0620   0.0701  0.0740  -0.13
ROIs1868_summer_47         summer  120    0.1%    1436  0.0460   0.0510  0.0544  -0.11
ROIs1970_fall_116          fall     73   11.3%    1123  0.0630   0.0675  0.0732  -0.07
ROIs2017_winter_109        winter  137    1.7%     871  0.0625   0.0648  0.0670  -0.04
ROIs1970_fall_33           fall     83    2.6%     735  0.0775   0.0787  0.0829  -0.02
ROIs1970_fall_91           fall     88    3.7%    1051  0.0573   0.0583  0.0657  -0.02
ROIs2017_winter_126        winter   92    0.9%     827  0.0793   0.0760  0.0761  +0.04
ROIs1970_fall_147          fall     90    2.6%    1249  0.0582   0.0545  0.0594  +0.06
ROIs2017_winter_104        winter  127    9.4%     929  0.0677   0.0621  0.0660  +0.08
ROIs1868_summer_104        summer   32    7.0%    1366  0.0803   0.0560  0.0629  +0.30
ROIs1970_fall_129          fall     41    8.3%    1707  0.1017   0.0817  0.0882  +0.20
ROIs1158_spring_148        spring  140    1.3%     997  0.0862   0.0783  0.0857  +0.09
ROIs1970_fall_132          fall     87    0.4%    1159  0.1095   0.0945  0.0978  +0.14
ROIs1868_summer_17         summer  119    0.0%     882  0.0843   0.0722  0.0745  +0.14
ROIs1158_spring_21         spring  121   18.1%    1105  0.0981   0.0815  0.0810  +0.17
ROIs2017_winter_81         winter  150    0.9%     846  0.0801   0.0662  0.0724  +0.17
ROIs1158_spring_9          spring  107    0.0%     767  0.0646   0.0439  0.0471  +0.32
ROIs1868_summer_56         summer  103    0.3%     862  0.0796   0.0564  0.0612  +0.29
ROIs2017_winter_62         winter  153    0.0%     878  0.0906   0.0698  0.0729  +0.23
ROIs1970_fall_134          fall     77   25.7%     710  0.1048   0.0627  0.0665  +0.40
ROIs1158_spring_145        spring  128    1.0%     676  0.1145   0.0832  0.0858  +0.27
ROIs1868_summer_120        summer  102   33.5%    1332  0.1130   0.0732  0.0725  +0.35
ROIs1158_spring_123        spring  138   26.0%     560  0.1112   0.0595  0.0649  +0.47

=== pooled skill vs per-season baseline (all bands / surface bands only) ===
  all scenes                   (30 scenes)  L1-only +0.02 / +0.02   A3-g3 -0.01 / -0.01
  without worst scene          (29 scenes)  L1-only +0.06 / +0.06   A3-g3 +0.02 / +0.03
  without worst 2              (28 scenes)  L1-only +0.11 / +0.10   A3-g3 +0.06 / +0.06
  without bright-water scenes  (29 scenes)  L1-only +0.05 / +0.05   A3-g3 +0.01 / +0.01

  scenes where L1-only is worse than the per-season baseline: 13 of 30
(pytorch-img2img) dll1801@DEGGS111PC16:~/mdpi_manuscript/code/bachelor-thesis/codebase$ SPLIT=val python scene_diagnostics.py 
=== val: per scene, L1 over all bands (seed means), sorted by where L1-only loses most to the per-season baseline ===
scene                      seas      n  NDWI>0  vis DN    base  L1-only   A3-g3  skill
ROIs1970_fall_81           fall     85    0.0%     nan  0.0558   0.0741  0.0808  -0.33
ROIs1970_fall_37           fall     87    0.3%     867  0.0381   0.0522  0.0541  -0.37
ROIs1158_spring_6          spring  137    0.0%    1384  0.0538   0.0601  0.0658  -0.12
ROIs1868_summer_8          summer  111    0.6%     746  0.0533   0.0585  0.0626  -0.10
ROIs1970_fall_41           fall     80   57.8%     574  0.1468   0.1535  0.1310  -0.05
ROIs1158_spring_97         spring  141    0.9%     583  0.0394   0.0425  0.0491  -0.08
ROIs1158_spring_41         spring  133    0.0%     nan  0.0422   0.0426  0.0422  -0.01
ROIs1158_spring_40         spring  104    0.0%     832  0.0682   0.0678  0.0790  +0.01
ROIs1970_fall_85           fall     76    0.2%     754  0.0554   0.0540  0.0595  +0.02
ROIs1158_spring_109        spring   65    3.7%     901  0.0647   0.0621  0.0670  +0.04
ROIs1158_spring_121        spring  121    2.0%     719  0.0733   0.0717  0.0775  +0.02
ROIs1868_summer_93         summer   24    0.2%     939  0.0987   0.0861  0.0898  +0.13
ROIs1970_fall_131          fall     46    1.8%    1044  0.0597   0.0511  0.0601  +0.15
ROIs1158_spring_83         spring  128    0.4%    1299  0.0741   0.0681  0.0697  +0.08
ROIs1868_summer_19         summer   93    0.0%     nan  0.1281   0.1188  0.1191  +0.07
ROIs1970_fall_118          fall     70    2.0%    1005  0.1057   0.0917  0.0961  +0.13
ROIs1970_fall_42           fall     82    0.0%    1390  0.0758   0.0568  0.0655  +0.25
ROIs2017_winter_77         winter  125    2.0%    1851  0.1273   0.1136  0.1193  +0.11
ROIs1970_fall_102          fall     89   24.5%     999  0.0966   0.0768  0.0793  +0.21
ROIs1868_summer_140        summer  121    2.4%     795  0.0707   0.0541  0.0587  +0.23
ROIs1970_fall_26           fall     90    0.2%     556  0.1120   0.0884  0.0980  +0.21
ROIs1970_fall_84           fall     89    5.8%     667  0.1536   0.1280  0.1229  +0.17
ROIs2017_winter_140        winter  165    0.1%     868  0.0993   0.0846  0.0876  +0.15
ROIs1868_summer_90         summer  101    7.6%     663  0.1091   0.0823  0.0844  +0.25
ROIs2017_winter_21         winter  152    0.0%    1032  0.0746   0.0536  0.0586  +0.28
ROIs2017_winter_84         winter  149   36.2%     953  0.1045   0.0779  0.0779  +0.25
ROIs1868_summer_11         summer  103    0.0%     nan  0.0776   0.0237  0.0297  +0.69
ROIs2017_winter_61         winter  142    0.1%     818  0.1842   0.1342  0.1408  +0.27
ROIs1868_summer_146        summer  113   43.0%    1078  0.1292   0.0543  0.0563  +0.58
ROIs1868_summer_76         summer  116   75.4%     616  0.1881   0.0231  0.0236  +0.88

=== pooled skill vs per-season baseline (all bands / surface bands only) ===
  all scenes                   (30 scenes)  L1-only +0.22 / +0.22   A3-g3 +0.18 / +0.18
  without worst scene          (29 scenes)  L1-only +0.22 / +0.23   A3-g3 +0.19 / +0.20
  without worst 2              (28 scenes)  L1-only +0.23 / +0.24   A3-g3 +0.20 / +0.21
  without bright-water scenes  (30 scenes)  L1-only +0.22 / +0.22   A3-g3 +0.18 / +0.18

  scenes where L1-only is worse than the per-season baseline: 7 of 30
(pytorch-img2img) dll1801@DEGGS111PC16:~/mdpi_manuscript/code/bachelor-thesis/codebase$ 