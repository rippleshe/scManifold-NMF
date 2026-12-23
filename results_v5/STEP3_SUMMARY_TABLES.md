# `scManifold-NMF` v5 — Step 3 Results Summary

## 1. 4 NB Synthetic Benchmarks (v5 vs scHPF vs Baselines)

| dataset | model | knn_pres | trust | geodesic_r | knn_t_r2 | cos_mean | cos_min | collapsed | train_s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sim_bifurcation | scManifold-NMF-v5 | 0.4804 | 0.9587 | 0.5727 | 0.9951 | 0.967 | 0.9537 | 0.0 | 4.1367 |
| sim_bifurcation | scHPF | 0.4185 | 0.9306 | 0.4452 | 0.9926 | 0.9557 | 0.8791 | 0.0 | 0.204 |
| sim_cycle | scManifold-NMF-v5 | 0.5062 | 0.9861 | 0.8605 | 0.8577 | 0.9699 | 0.9551 | 0.0 | 3.3353 |
| sim_cycle | scHPF | 0.5704 | 0.9875 | 0.792 | 0.8013 | 0.9839 | 0.9675 | 0.0 | 0.17 |
| trajectory_corr | scManifold-NMF-v5 | 0.7311 | 0.9929 | 0.8255 | 0.9973 | 0.9708 | 0.9555 | 0.0 | 3.7167 |
| trajectory_corr | scHPF | 0.8323 | 0.9987 | 0.7223 | 0.9971 | 0.9789 | 0.9368 | 0.0 | 0.1577 |
| sim_realspan_hk | scManifold-NMF-v5 | 0.6837 | 0.9942 | 0.6863 | 0.9916 | 0.9391 | 0.9185 | 0.0 | 3.0867 |
| sim_realspan_hk | scHPF | 0.6248 | 0.987 | 0.5199 | 0.9786 | 0.7885 | 0.0786 | 1.0 | 0.1527 |
| sim_bifurcation | cNMF | 0.4219 | 0.9324 | 0.4588 | 0.9928 | 0.9518 | 0.8845 | 0.0 | 3.252 |
| sim_bifurcation | GNMF | 0.4751 | 0.9572 | 0.5604 | 0.9949 | 0.9591 | 0.9433 | 0.0 | 0.666 |
| sim_bifurcation | LinearSCVI | 0.5179 | 0.9684 | 0.6013 | 0.9943 | 0.545 | 0.3632 | 0.0 | 23.1442 |
| sim_bifurcation | scPNMF | 0.5029 | 0.9608 | 0.5664 | 0.9922 | 0.7634 | 0.0024 | 1.0 | 0.9574 |
| sim_bifurcation | NMF-CD | 0.474 | 0.9569 | 0.5472 | 0.995 | 0.9577 | 0.9402 | 0.0 | 3.0102 |
| sim_bifurcation | PCA | 0.4803 | 0.9583 | 0.5797 | 0.9944 | 0.6476 | 0.3475 | 0.0 | 0.3288 |
| sim_bifurcation | DiffusionMap | 0.3371 | 0.8962 | 0.3171 | 0.9909 | nan | nan | 0.0 | 2.3706 |
| sim_cycle | cNMF | 0.5568 | 0.9871 | 0.797 | 0.7971 | 0.9828 | 0.9654 | 0.0 | 1.79 |
| sim_cycle | GNMF | 0.5136 | 0.9865 | 0.8274 | 0.8591 | 0.9565 | 0.9367 | 0.0 | 0.7078 |
| sim_cycle | LinearSCVI | 0.4549 | 0.9806 | 0.7776 | 0.826 | 0.5339 | 0.2365 | 0.0 | 23.039 |
| sim_cycle | scPNMF | 0.5018 | 0.9856 | 0.8728 | 0.8529 | 0.9037 | 0.4687 | 0.6 | 0.8388 |
| sim_cycle | NMF-CD | 0.5309 | 0.9883 | 0.8431 | 0.8663 | 0.9555 | 0.9346 | 0.0 | 3.211 |
| sim_cycle | PCA | 0.4927 | 0.9852 | 0.8544 | 0.856 | 0.673 | 0.2075 | 0.0 | 0.331 |
| sim_cycle | DiffusionMap | 0.4496 | 0.9814 | 0.4368 | 0.8378 | nan | nan | 0.0 | 1.4352 |
| trajectory_corr | cNMF | 0.8405 | 0.9988 | 0.7202 | 0.9971 | 0.9759 | 0.9363 | 0.0 | 1.386 |
| trajectory_corr | GNMF | 0.7409 | 0.9936 | 0.7917 | 0.9976 | 0.961 | 0.9417 | 0.0 | 0.6846 |
| trajectory_corr | LinearSCVI | 0.5913 | 0.9812 | 0.7245 | 0.9962 | 0.5559 | 0.2663 | 0.0 | 23.0264 |
| trajectory_corr | scPNMF | 0.6318 | 0.984 | 0.809 | 0.9954 | 0.8407 | 0.1963 | 0.8 | 0.9286 |
| trajectory_corr | NMF-CD | 0.7574 | 0.9947 | 0.7714 | 0.9978 | 0.9575 | 0.9349 | 0.0 | 3.7814 |
| trajectory_corr | PCA | 0.7014 | 0.9913 | 0.8043 | 0.9971 | 0.7113 | 0.4813 | 0.0 | 0.3322 |
| trajectory_corr | DiffusionMap | 0.5026 | 0.975 | 0.4679 | 0.9937 | nan | nan | 0.0 | 1.4308 |
| sim_realspan_hk | cNMF | 0.6751 | 0.994 | 0.5907 | 0.9893 | 0.8918 | 0.8047 | 0.4 | 0.904 |
| sim_realspan_hk | GNMF | 0.6796 | 0.9939 | 0.6497 | 0.9904 | 0.8573 | 0.2673 | 0.8 | 0.6714 |
| sim_realspan_hk | LinearSCVI | 0.6299 | 0.9926 | 0.6233 | 0.9899 | 0.5303 | 0.2692 | 0.0 | 23.3426 |
| sim_realspan_hk | scPNMF | 0.644 | 0.993 | 0.6623 | 0.9895 | 0.8192 | 0.0988 | 1.0 | 0.6348 |
| sim_realspan_hk | NMF-CD | 0.6991 | 0.9946 | 0.6437 | 0.9922 | 0.8892 | 0.8629 | 0.0 | 1.9362 |
| sim_realspan_hk | PCA | 0.6234 | 0.9926 | 0.6478 | 0.9897 | 0.6092 | 0.3466 | 0.0 | 0.329 |
| sim_realspan_hk | DiffusionMap | 0.5921 | 0.99 | 0.3587 | 0.9825 | nan | nan | 0.0 | 1.4368 |

## 2. 7 Core Real Benchmarks (v5 vs scHPF vs Baselines)

| dataset | model | knn_pres | trust | geodesic_r | c_dpt_rho | offdiag_cos | ora_uniq | train_s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| paul15 | scManifold-NMF-v5 | 0.5005 | 0.9622 | 0.8448 | 0.7925 | 0.1077 | 373.0 | 3.56 |
| paul15 | scHPF | 0.3859 | 0.9328 | 0.761 | 0.8426 | 0.3787 | 200.3333 | 0.2157 |
| pancreas | scManifold-NMF-v5 | 0.5396 | 0.984 | 0.8748 | 0.9392 | 0.1379 | 358.0 | 4.7163 |
| pancreas | scHPF | 0.3669 | 0.9568 | 0.6956 | 0.9123 | 0.1607 | 131.3333 | 0.2427 |
| bonemarrow | scManifold-NMF-v5 | 0.4578 | 0.9793 | 0.733 | 0.8699 | 0.1261 | 159.3333 | 5.952 |
| bonemarrow | scHPF | 0.3415 | 0.9653 | 0.7308 | 0.863 | 0.4231 | 118.6667 | 0.3027 |
| baron2016 | scManifold-NMF-v5 | 0.3303 | 0.9603 | 0.7117 | nan | 0.1002 | 345.3333 | 6.505 |
| baron2016 | scHPF | 0.16 | 0.9179 | 0.7577 | nan | 0.0975 | 242.6667 | 0.342 |
| hca | scManifold-NMF-v5 | 0.4207 | 0.9706 | 0.754 | nan | 0.0882 | 402.0 | 13.2743 |
| hca | scHPF | 0.2652 | 0.9411 | 0.6688 | nan | 0.152 | 384.6667 | 0.7417 |
| kang2018_donor | scManifold-NMF-v5 | 0.3641 | 0.9744 | 0.7912 | nan | 0.0715 | 280.3333 | 17.6293 |
| kang2018_donor | scHPF | 0.1891 | 0.9425 | 0.6285 | nan | 0.1855 | 294.6667 | 1.1467 |
| pbmc68k | scManifold-NMF-v5 | 0.264 | 0.933 | 0.6968 | nan | 0.0339 | 319.6667 | 16.6 |
| pbmc68k | scHPF | 0.1208 | 0.8574 | 0.5563 | nan | 0.3394 | 311.6667 | 0.901 |
| paul15 | cNMF | 0.3377 | 0.9154 | 0.6915 | 0.7576 | 0.4029 | 122.3333 | 123.52 |
| paul15 | GNMF | 0.5108 | 0.9648 | 0.6508 | 0.849 | 0.1837 | 275.0 | 3.503 |
| paul15 | LinearSCVI | 0.5122 | 0.9618 | 0.7127 | 0.6044 | 0.324 | 80.3333 | 84.7493 |
| paul15 | scPNMF | 0.447 | 0.9518 | 0.8322 | 0.7083 | 0.0425 | 279.3333 | 3.716 |
| paul15 | NMF-CD | 0.5205 | 0.9621 | 0.7538 | 0.8015 | 0.4392 | 264.6667 | 61.834 |
| paul15 | PCA | 0.6786 | 0.9907 | 0.8064 | 0.8922 | 0.3409 | 228.0 | 1.7613 |
| paul15 | DiffusionMap | 0.4288 | 0.9608 | 0.3186 | 0.9489 | nan | nan | 9.8807 |
| pancreas | cNMF | 0.4271 | 0.9732 | 0.7214 | 0.95 | 0.2261 | 188.3333 | 25.2233 |
| pancreas | GNMF | 0.5445 | 0.9845 | 0.7672 | 0.9464 | 0.2495 | 340.0 | 4.014 |
| pancreas | LinearSCVI | 0.5926 | 0.9896 | 0.7658 | 0.9148 | 0.3312 | 182.3333 | 113.9083 |
| pancreas | scPNMF | 0.3957 | 0.9609 | 0.8733 | 0.9281 | 0.0441 | 313.0 | 4.1087 |
| pancreas | NMF-CD | 0.5636 | 0.9863 | 0.7253 | 0.916 | 0.519 | 332.0 | 32.65 |
| pancreas | PCA | 0.6483 | 0.9918 | 0.8551 | 0.9311 | 0.2828 | 171.0 | 2.14 |
| pancreas | DiffusionMap | 0.5025 | 0.9822 | 0.2863 | 0.9465 | nan | nan | 7.2373 |
| bonemarrow | cNMF | 0.3682 | 0.9673 | 0.7421 | 0.8957 | 0.4439 | 123.3333 | 151.1267 |
| bonemarrow | GNMF | 0.4481 | 0.9786 | 0.687 | 0.8966 | 0.2269 | 140.3333 | 5.7603 |
| bonemarrow | LinearSCVI | 0.4532 | 0.977 | 0.6667 | 0.8716 | 0.2996 | 73.6667 | 168.156 |
| bonemarrow | scPNMF | 0.4012 | 0.9731 | 0.7151 | 0.9242 | 0.0332 | 171.6667 | 6.0597 |
| bonemarrow | NMF-CD | 0.4909 | 0.9819 | 0.7574 | 0.8509 | 0.5149 | 139.0 | 102.381 |
| bonemarrow | PCA | 0.5899 | 0.9904 | 0.7977 | 0.9248 | 0.3238 | 135.3333 | 3.862 |
| bonemarrow | DiffusionMap | 0.3851 | 0.9733 | 0.4658 | 0.9161 | nan | nan | 12.9653 |
| baron2016 | GNMF | 0.326 | 0.9606 | 0.7738 | nan | 0.2201 | 313.0 | 10.5997 |
| baron2016 | LinearSCVI | 0.3147 | 0.9599 | 0.7036 | nan | 0.3021 | 157.3333 | 336.335 |
| baron2016 | scPNMF | 0.2773 | 0.9512 | 0.6978 | nan | 0.0292 | 217.0 | 10.8327 |
| baron2016 | NMF-CD | 0.3295 | 0.9612 | 0.7702 | nan | 0.2861 | 306.6667 | 222.424 |
| baron2016 | PCA | 0.4824 | 0.9792 | 0.6668 | nan | 0.2816 | 196.6667 | 8.0613 |
| baron2016 | DiffusionMap | 0.1806 | 0.9181 | 0.5647 | nan | nan | nan | 32.386 |
| baron2016 | cNMF | 0.1518 | 0.902 | 0.6549 | nan | 0.1734 | 396.3333 | 51.6933 |
| hca | GNMF | 0.4241 | 0.976 | 0.711 | nan | 0.1348 | 367.6667 | 22.5287 |
| hca | LinearSCVI | 0.4051 | 0.9762 | 0.7532 | nan | 0.3093 | 216.6667 | 338.2487 |
| hca | scPNMF | 0.4014 | 0.9722 | 0.7676 | nan | 0.022 | 378.0 | 24.043 |
| hca | NMF-CD | 0.4135 | 0.9762 | 0.6955 | nan | 0.1896 | 347.0 | 434.455 |
| hca | PCA | 0.5886 | 0.9906 | 0.852 | nan | 0.2937 | 299.3333 | 20.9237 |
| hca | DiffusionMap | 0.2963 | 0.9663 | 0.4831 | nan | nan | nan | 90.358 |
| hca | cNMF | 0.2402 | 0.9368 | 0.6545 | nan | 0.1851 | 295.3333 | 69.4367 |
| kang2018_donor | GNMF | 0.3689 | 0.9775 | 0.7915 | nan | 0.1501 | 323.0 | 18.312 |
| kang2018_donor | LinearSCVI | 0.3106 | 0.9697 | 0.6155 | nan | 0.3281 | 270.3333 | 149.231 |
| kang2018_donor | scPNMF | 0.3375 | 0.9725 | 0.8059 | nan | 0.0192 | 257.6667 | 17.2197 |
| kang2018_donor | NMF-CD | 0.3625 | 0.9772 | 0.7759 | nan | 0.22 | 321.0 | 14.106 |
| kang2018_donor | PCA | 0.4807 | 0.9859 | 0.7772 | nan | 0.2485 | 282.6667 | 15.764 |
| kang2018_donor | DiffusionMap | 0.2648 | 0.9606 | 0.2724 | nan | nan | nan | 52.654 |
| kang2018_donor | cNMF | 0.1911 | 0.9338 | 0.6271 | nan | 0.3557 | 398.3333 | 16.3067 |
| pbmc68k | GNMF | 0.2701 | 0.9459 | 0.6332 | nan | 0.0892 | 350.0 | 6.6007 |
| pbmc68k | LinearSCVI | 0.1697 | 0.8975 | 0.4369 | nan | 0.3152 | 152.0 | 92.5817 |
| pbmc68k | scPNMF | 0.2568 | 0.939 | 0.6783 | nan | 0.0081 | 300.6667 | 6.2737 |
| pbmc68k | NMF-CD | 0.2659 | 0.9434 | 0.7034 | nan | 0.1275 | 328.0 | 221.335 |
| pbmc68k | PCA | 0.42 | 0.9706 | 0.6128 | nan | 0.3049 | 340.6667 | 5.3943 |
| pbmc68k | DiffusionMap | 0.1544 | 0.8789 | 0.3262 | nan | nan | nan | 18.1963 |
| pbmc68k | cNMF | 0.1085 | 0.8405 | 0.5836 | nan | 0.5053 | 320.0 | 15.52 |

## 3. Kang2018 Cross-Donor IFN-beta Decoupling

| dataset | model | ifn_auc | ifn_ct_eta2 | knn_pres | geodesic_r | offdiag_cos |
| --- | --- | --- | --- | --- | --- | --- |
| kang2018_donor | scManifold-NMF-v5 | 0.9986 | 0.0812 | 0.3641 | 0.7912 | 0.0715 |
| kang2018_donor | scHPF | 0.9919 | 0.4247 | 0.1891 | 0.6285 | 0.1855 |
| nan | GNMF | 0.9987 | 0.0565 | 0.3689 | 0.7915 | 0.1501 |
| nan | LinearSCVI | nan | nan | 0.3106 | 0.6155 | 0.3281 |
| nan | scPNMF | 0.9978 | 0.2219 | 0.3375 | 0.8059 | 0.0192 |
| nan | NMF-CD | 0.9842 | 0.634 | 0.3625 | 0.7759 | 0.22 |
| nan | NNDSVD-Ortho | 0.9988 | 0.0577 | 0.3625 | 0.7811 | 0.1668 |
| nan | NN-AE-Ortho | 0.9986 | 0.0842 | 0.3187 | 0.8184 | 0.0859 |
| nan | PCA | nan | nan | 0.4807 | 0.7772 | 0.2485 |
| nan | DiffusionMap | nan | nan | 0.2648 | 0.2724 | nan |
| nan | cNMF | 0.9653 | 0.6332 | 0.1911 | 0.6271 | 0.3557 |

## 4. Clean 5-Row Structural Ablation (3 seeds)

| dataset | variant | knn_pres | geodesic_r | c_dpt_rho | offdiag_cos | ora_uniq | cos_mean | collapsed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sim_bifurcation | v5 (Full) | 0.4804 | 0.5727 | 0.8613 | nan | nan | 0.967 | 0.0 |
| sim_bifurcation | w/o KKT | 0.4803 | 0.5728 | 0.8668 | nan | nan | 0.9682 | 0.0 |
| sim_bifurcation | w/o Manifold | 0.4807 | 0.5706 | 0.8588 | nan | nan | 0.964 | 0.0 |
| sim_bifurcation | w/o Ortho | 0.4801 | 0.5716 | 0.864 | nan | nan | 0.9666 | 0.0 |
| sim_bifurcation | w/o Basal | 0.4803 | 0.5728 | 0.8631 | nan | nan | 0.9669 | 0.0 |
| sim_bifurcation | w/o SPA | 0.4803 | 0.5736 | 0.8605 | nan | nan | 0.9672 | 0.0 |
| sim_realspan_hk | v5 (Full) | 0.6837 | 0.6863 | 0.9877 | nan | nan | 0.9391 | 0.0 |
| sim_realspan_hk | w/o KKT | 0.6767 | 0.6926 | 0.9923 | nan | nan | 0.943 | 0.0 |
| sim_realspan_hk | w/o Manifold | 0.6882 | 0.6779 | 0.9924 | nan | nan | 0.9348 | 0.0 |
| sim_realspan_hk | w/o Ortho | 0.6862 | 0.6829 | 0.9887 | nan | nan | 0.9264 | 0.0 |
| sim_realspan_hk | w/o Basal | 0.6859 | 0.6881 | 0.9937 | nan | nan | 0.9278 | 0.0 |
| sim_realspan_hk | w/o SPA | 0.6837 | 0.6863 | 0.9877 | nan | nan | 0.9391 | 0.0 |
| paul15 | v5 (Full) | 0.5005 | 0.8448 | 0.7925 | 0.1077 | 373.0 | nan | nan |
| paul15 | w/o KKT | 0.3864 | 0.8559 | 0.6071 | 0.0596 | 392.0 | nan | nan |
| paul15 | w/o Manifold | 0.5009 | 0.7732 | 0.8028 | 0.1069 | 294.3333 | nan | nan |
| paul15 | w/o Ortho | 0.5186 | 0.8481 | 0.828 | 0.1465 | 376.6667 | nan | nan |
| paul15 | w/o Basal | 0.5227 | 0.8554 | 0.7841 | 0.1142 | 292.3333 | nan | nan |
| paul15 | w/o SPA | 0.5005 | 0.8448 | 0.7925 | 0.1077 | 373.0 | nan | nan |
| pancreas | v5 (Full) | 0.5396 | 0.8748 | 0.9392 | 0.1379 | 358.0 | nan | nan |
| pancreas | w/o KKT | 0.5191 | 0.8992 | 0.9014 | 0.0703 | 269.0 | nan | nan |
| pancreas | w/o Manifold | 0.5288 | 0.8535 | 0.9286 | 0.1398 | 356.0 | nan | nan |
| pancreas | w/o Ortho | 0.5564 | 0.87 | 0.9395 | 0.1929 | 364.0 | nan | nan |
| pancreas | w/o Basal | 0.5418 | 0.8685 | 0.9395 | 0.1274 | 325.6667 | nan | nan |
| pancreas | w/o SPA | 0.5396 | 0.8748 | 0.9392 | 0.1379 | 358.0 | nan | nan |
| bonemarrow | v5 (Full) | 0.4578 | 0.733 | 0.8699 | 0.1261 | 159.3333 | nan | nan |
| bonemarrow | w/o KKT | 0.4185 | 0.704 | 0.863 | 0.0652 | 93.0 | nan | nan |
| bonemarrow | w/o Manifold | 0.4459 | 0.6717 | 0.8967 | 0.1291 | 147.0 | nan | nan |
| bonemarrow | w/o Ortho | 0.4712 | 0.7516 | 0.8756 | 0.1897 | 152.0 | nan | nan |
| bonemarrow | w/o Basal | 0.4559 | 0.7498 | 0.8902 | 0.1197 | 145.6667 | nan | nan |
| bonemarrow | w/o SPA | 0.4578 | 0.733 | 0.8699 | 0.1261 | 159.3333 | nan | nan |

## 5. Unrolled KKT Depth Sensitivity (T in {0, 1, 2, 4, 6})

| dataset | T_kkt | knn_pres | geodesic_r | c_dpt_rho | test_mse | offdiag_cos | ora_uniq | cos_mean | train_s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| paul15 | 0 | 0.383 | 0.8554 | 0.5955 | 0.8946 | 0.0596 | 404.0 | nan | 3.015 |
| paul15 | 1 | 0.4664 | 0.8482 | 0.7186 | 0.8489 | 0.0783 | 409.0 | nan | 3.138 |
| paul15 | 2 | 0.4856 | 0.8482 | 0.7641 | 0.8398 | 0.0933 | 396.0 | nan | 3.306 |
| paul15 | 4 | 0.5004 | 0.8453 | 0.7916 | 0.8336 | 0.1073 | 381.0 | nan | 3.643 |
| paul15 | 6 | 0.5052 | 0.8434 | 0.8165 | 0.8314 | 0.1135 | 380.0 | nan | 3.713 |
| pancreas | 0 | 0.5172 | 0.8989 | 0.8868 | 0.6228 | 0.0701 | 266.0 | nan | 3.181 |
| pancreas | 1 | 0.5171 | 0.8853 | 0.9373 | 0.5726 | 0.1022 | 319.0 | nan | 3.309 |
| pancreas | 2 | 0.5263 | 0.8792 | 0.9398 | 0.5612 | 0.1207 | 345.0 | nan | 3.347 |
| pancreas | 4 | 0.5405 | 0.8752 | 0.9388 | 0.5527 | 0.1378 | 357.0 | nan | 3.671 |
| pancreas | 6 | 0.5448 | 0.8739 | 0.9377 | 0.5497 | 0.142 | 360.0 | nan | 3.941 |
| bonemarrow | 0 | 0.4201 | 0.7003 | 0.8739 | 0.7444 | 0.0651 | 95.0 | nan | 4.191 |
| bonemarrow | 1 | 0.4448 | 0.7066 | 0.8731 | 0.7062 | 0.095 | 139.0 | nan | 4.482 |
| bonemarrow | 2 | 0.4522 | 0.7182 | 0.8761 | 0.6952 | 0.1085 | 155.0 | nan | 4.673 |
| bonemarrow | 4 | 0.4584 | 0.7323 | 0.8689 | 0.6887 | 0.1265 | 148.0 | nan | 4.712 |
| bonemarrow | 6 | 0.4618 | 0.7369 | 0.8594 | 0.686 | 0.139 | 146.0 | nan | 5.991 |
| sim_realspan_hk | 0 | 0.6604 | 0.6894 | 0.995 | 0.6543 | nan | nan | 0.9339 | 2.645 |
| sim_realspan_hk | 1 | 0.663 | 0.6852 | 0.9954 | 0.6466 | nan | nan | 0.9307 | 3.124 |
| sim_realspan_hk | 2 | 0.6658 | 0.6829 | 0.9952 | 0.6455 | nan | nan | 0.9304 | 4.006 |
| sim_realspan_hk | 4 | 0.6689 | 0.6817 | 0.9955 | 0.6445 | nan | nan | 0.93 | 4.348 |
| sim_realspan_hk | 6 | 0.6705 | 0.6819 | 0.9951 | 0.6437 | nan | nan | 0.9296 | 4.163 |

## 6. Unsupervised Rank K Selection Guide

| dataset | K | val_mse | j50_stability | cos_stability | offdiag_cos | knn_pres | ora_uniq |
| --- | --- | --- | --- | --- | --- | --- | --- |
| paul15 | 6 | 0.8421 | 0.9869 | 0.9999 | 0.1283 | 0.3641 | 91 |
| paul15 | 8 | 0.8343 | 0.9524 | 0.9997 | 0.1206 | 0.433 | 231 |
| paul15 | 10 | 0.8288 | 0.9348 | 0.9981 | 0.1189 | 0.4849 | 376 |
| paul15 | 12 | 0.8249 | 0.9359 | 0.9955 | 0.1073 | 0.5004 | 381 |
| paul15 | 16 | 0.8172 | 0.6487 | 0.8653 | 0.09 | 0.5196 | 342 |
| paul15 | 20 | 0.8129 | 0.6463 | 0.849 | 0.0798 | 0.5198 | 387 |
| paul15 | 24 | 0.8083 | 0.6152 | 0.7859 | 0.0695 | 0.5185 | 417 |
| pancreas | 6 | 0.5779 | 0.9673 | 0.9999 | 0.158 | 0.4231 | 183 |
| pancreas | 8 | 0.5692 | 0.9755 | 0.9999 | 0.1503 | 0.473 | 204 |
| pancreas | 10 | 0.56 | 0.9727 | 0.9999 | 0.1378 | 0.5405 | 357 |
| pancreas | 12 | 0.5549 | 0.9674 | 0.9999 | 0.1309 | 0.5624 | 299 |
| pancreas | 16 | 0.5469 | 0.9667 | 0.9978 | 0.1084 | 0.6044 | 375 |
| pancreas | 20 | 0.5408 | 0.829 | 0.9317 | 0.093 | 0.6161 | 413 |
| pancreas | 24 | 0.5364 | 0.7169 | 0.8977 | 0.0824 | 0.6272 | 418 |
| bonemarrow | 6 | 0.7127 | 0.9804 | 0.9999 | 0.142 | 0.3352 | 87 |
| bonemarrow | 8 | 0.7033 | 0.9853 | 0.9999 | 0.14 | 0.4142 | 120 |
| bonemarrow | 10 | 0.6974 | 0.9805 | 0.9999 | 0.1378 | 0.4386 | 151 |
| bonemarrow | 12 | 0.693 | 0.9805 | 0.9997 | 0.1265 | 0.4584 | 148 |
| bonemarrow | 16 | 0.6853 | 0.4819 | 0.765 | 0.1048 | 0.4836 | 174 |
| bonemarrow | 20 | 0.6775 | 0.9725 | 0.9995 | 0.0944 | 0.52 | 197 |
| bonemarrow | 24 | 0.6755 | 0.5288 | 0.7388 | 0.0725 | 0.5011 | 229 |

## 7. Dual-Protocol Coordinate Fairness Audit (Spherical L2 vs Native Raw)

| dataset | protocol | model | knn_pres | trust | geodesic_r | c_dpt_rho |
| --- | --- | --- | --- | --- | --- | --- |
| pancreas | Spherical_L2 | scManifold-NMF-v5 | 0.5405 | 0.984 | 0.8752 | 0.9388 |
| pancreas | Native_Raw | scManifold-NMF-v5 | 0.5498 | 0.9851 | 0.8502 | 0.9458 |
| pancreas | Spherical_L2 | cNMF | 0.4332 | 0.9746 | 0.7275 | 0.9514 |
| pancreas | Native_Raw | cNMF | 0.3816 | 0.9691 | 0.5711 | 0.9009 |
| pancreas | Spherical_L2 | scPNMF | 0.3959 | 0.9609 | 0.8733 | 0.9282 |
| pancreas | Native_Raw | scPNMF | 0.4175 | 0.9655 | 0.8462 | 0.9329 |
| pancreas | Spherical_L2 | NMF-CD | 0.5636 | 0.9863 | 0.7253 | 0.916 |
| pancreas | Native_Raw | NMF-CD | 0.5571 | 0.9861 | 0.7181 | 0.9015 |
| pancreas | Spherical_L2 | scHPF | 0.3858 | 0.9617 | 0.6816 | 0.9277 |
| pancreas | Native_Raw | scHPF | 0.3551 | 0.9561 | 0.454 | 0.8785 |
| pancreas | Spherical_L2 | PCA | 0.6687 | 0.9927 | 0.8824 | 0.8407 |
| pancreas | Native_Raw | PCA | 0.6484 | 0.9918 | 0.8551 | 0.931 |
| pancreas | Spherical_L2 | DiffusionMap | 0.4939 | 0.9819 | 0.5434 | 0.9508 |
| pancreas | Native_Raw | DiffusionMap | 0.4955 | 0.9819 | 0.2929 | 0.9457 |
| paul15 | Spherical_L2 | scManifold-NMF-v5 | 0.5004 | 0.962 | 0.8453 | 0.7916 |
| paul15 | Native_Raw | scManifold-NMF-v5 | 0.5369 | 0.9788 | 0.8613 | 0.9322 |
| paul15 | Spherical_L2 | cNMF | 0.3392 | 0.9157 | 0.6917 | 0.7736 |
| paul15 | Native_Raw | cNMF | 0.3993 | 0.9576 | 0.5378 | 0.8497 |
| paul15 | Spherical_L2 | scPNMF | 0.4482 | 0.9519 | 0.8322 | 0.7017 |
| paul15 | Native_Raw | scPNMF | 0.4835 | 0.9722 | 0.7642 | 0.9062 |
| paul15 | Spherical_L2 | NMF-CD | 0.5322 | 0.9628 | 0.7585 | 0.7777 |
| paul15 | Native_Raw | NMF-CD | 0.547 | 0.975 | 0.7846 | 0.9133 |
| paul15 | Spherical_L2 | scHPF | 0.3715 | 0.9277 | 0.7692 | 0.8751 |
| paul15 | Native_Raw | scHPF | 0.4024 | 0.9586 | 0.5597 | 0.8086 |
| paul15 | Spherical_L2 | PCA | 0.782 | 0.9961 | 0.8825 | 0.9067 |
| paul15 | Native_Raw | PCA | 0.6787 | 0.9906 | 0.8065 | 0.8838 |
| paul15 | Spherical_L2 | DiffusionMap | 0.4401 | 0.9634 | 0.5584 | 0.8413 |
| paul15 | Native_Raw | DiffusionMap | 0.4293 | 0.9604 | 0.322 | 0.9449 |
| bonemarrow | Spherical_L2 | scManifold-NMF-v5 | 0.4584 | 0.9794 | 0.7323 | 0.8689 |
| bonemarrow | Native_Raw | scManifold-NMF-v5 | 0.4695 | 0.9822 | 0.6975 | 0.8916 |
| bonemarrow | Spherical_L2 | cNMF | 0.3761 | 0.9687 | 0.7431 | 0.8962 |
| bonemarrow | Native_Raw | cNMF | 0.3557 | 0.9724 | 0.329 | 0.7789 |
| bonemarrow | Spherical_L2 | scPNMF | 0.4013 | 0.9731 | 0.7153 | 0.9246 |
| bonemarrow | Native_Raw | scPNMF | 0.4071 | 0.976 | 0.7228 | 0.7478 |
| bonemarrow | Spherical_L2 | NMF-CD | 0.4909 | 0.9819 | 0.7574 | 0.8509 |
| bonemarrow | Native_Raw | NMF-CD | 0.4775 | 0.982 | 0.5838 | 0.9244 |
| bonemarrow | Spherical_L2 | scHPF | 0.345 | 0.9667 | 0.7367 | 0.8622 |
| bonemarrow | Native_Raw | scHPF | 0.3468 | 0.9711 | 0.2992 | 0.7644 |
| bonemarrow | Spherical_L2 | PCA | 0.6653 | 0.9937 | 0.8814 | 0.7611 |
| bonemarrow | Native_Raw | PCA | 0.5899 | 0.9904 | 0.7977 | 0.9263 |
| bonemarrow | Spherical_L2 | DiffusionMap | 0.4086 | 0.9761 | 0.6559 | 0.9265 |
| bonemarrow | Native_Raw | DiffusionMap | 0.3886 | 0.9736 | 0.4685 | 0.9205 |
| sim_bifurcation | Spherical_L2 | scManifold-NMF-v5 | 0.4793 | 0.959 | 0.572 | 0.8826 |
| sim_bifurcation | Native_Raw | scManifold-NMF-v5 | 0.4705 | 0.9576 | 0.5665 | 0.8821 |
| sim_bifurcation | Spherical_L2 | cNMF | 0.4202 | 0.9348 | 0.4576 | 0.904 |
| sim_bifurcation | Native_Raw | cNMF | 0.2531 | 0.8662 | 0.2039 | 0.8568 |
| sim_bifurcation | Spherical_L2 | scPNMF | 0.5017 | 0.9631 | 0.5674 | 0.838 |
| sim_bifurcation | Native_Raw | scPNMF | 0.4804 | 0.9602 | 0.6058 | 0.8225 |
| sim_bifurcation | Spherical_L2 | NMF-CD | 0.4709 | 0.9571 | 0.5409 | 0.8987 |
| sim_bifurcation | Native_Raw | NMF-CD | 0.4657 | 0.9562 | 0.5342 | 0.8753 |
| sim_bifurcation | Spherical_L2 | scHPF | 0.416 | 0.9323 | 0.446 | 0.8895 |
| sim_bifurcation | Native_Raw | scHPF | 0.2472 | 0.8612 | 0.1958 | 0.8695 |
| sim_bifurcation | Spherical_L2 | PCA | 0.4754 | 0.9586 | 0.525 | 0.8635 |
| sim_bifurcation | Native_Raw | PCA | 0.476 | 0.9589 | 0.5766 | 0.8646 |
| sim_bifurcation | Spherical_L2 | DiffusionMap | 0.3215 | 0.8875 | 0.3418 | 0.5144 |
| sim_bifurcation | Native_Raw | DiffusionMap | 0.3244 | 0.8891 | 0.336 | 0.3709 |
