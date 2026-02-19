.PHONY: Q1 Q2 Q3 Q4 Q5 Q6 Q7 Q8 Q9

Q1:
	mkdir -p .cache/matplotlib .cache/fontconfig
	MPLCONFIGDIR=.cache/matplotlib XDG_CACHE_HOME=.cache UV_CACHE_DIR=.uv-cache uv run python TP1_Features/Q1_convolution_experiment.py

Q2:
	mkdir -p .cache/matplotlib .cache/fontconfig
	MPLCONFIGDIR=.cache/matplotlib XDG_CACHE_HOME=.cache UV_CACHE_DIR=.uv-cache uv run python TP1_Features/Q2_kernel_explanation.py

Q3:
	mkdir -p .cache/matplotlib .cache/fontconfig
	MPLCONFIGDIR=.cache/matplotlib XDG_CACHE_HOME=.cache UV_CACHE_DIR=.uv-cache uv run python TP1_Features/Q3_gradient_convolutions.py

Q4:
	mkdir -p .cache/matplotlib .cache/fontconfig
	MPLCONFIGDIR=.cache/matplotlib XDG_CACHE_HOME=.cache UV_CACHE_DIR=.uv-cache uv run python TP1_Features/Harris.py

Q5:
	mkdir -p .cache/matplotlib .cache/fontconfig
	MPLCONFIGDIR=.cache/matplotlib XDG_CACHE_HOME=.cache UV_CACHE_DIR=.uv-cache uv run python TP1_Features/Q5_harris_parameter_study.py

Q6:
	mkdir -p .cache/matplotlib .cache/fontconfig
	MPLCONFIGDIR=.cache/matplotlib XDG_CACHE_HOME=.cache UV_CACHE_DIR=.uv-cache uv run python TP1_Features/Q6_orb_kaze_comparison.py

Q7:
	mkdir -p .cache/matplotlib .cache/fontconfig
	MPLCONFIGDIR=.cache/matplotlib XDG_CACHE_HOME=.cache UV_CACHE_DIR=.uv-cache uv run python TP1_Features/Q7_descriptor_invariance.py

Q8:
	mkdir -p .cache/matplotlib .cache/fontconfig
	MPLCONFIGDIR=.cache/matplotlib XDG_CACHE_HOME=.cache UV_CACHE_DIR=.uv-cache uv run python TP1_Features/Q8_matching_strategies_comparison.py

Q9:
	mkdir -p .cache/matplotlib .cache/fontconfig
	MPLCONFIGDIR=.cache/matplotlib XDG_CACHE_HOME=.cache UV_CACHE_DIR=.uv-cache uv run python TP1_Features/Q9_quantitative_matching_evaluation.py
