# =============================================================================
# Sorrel Manuscript — Modular Dual-Venue Build & Verification Makefile
#
# Targets:
#   make -C paper pdf         Build main.pdf (eLife / PLOS Comp Bio) + supplement.pdf
#   make -C paper compact     Build main_compact.pdf (Nature Methods / Cell Reports Methods)
#   make -C paper supplement  Build supplement/supplement.pdf
#   make -C paper figures     Build data-driven or watermarked draft vector PDFs
#   make -C paper status      Print checklist of all remaining \PendingMetric bindings
#   make -C paper check       Validate metric schemas + run LaTeX AST/ref/cite linter
#   make -C paper clean       Remove auxiliary build files and compiled PDFs (keeps .tex/.bib/.py and figures/)
# =============================================================================

PYTHON      ?= python3
LATEXMK     ?= latexmk
PDFLATEX    ?= pdflatex
BIBTEX      ?= bibtex
DATA_DIR    ?=
FIG_FLAGS   ?= --placeholder-draft

ifdef DATA_DIR
  FIG_CMD := $(PYTHON) figures/build_figures.py --data-dir "$(DATA_DIR)"
else
  FIG_CMD := $(PYTHON) figures/build_figures.py $(FIG_FLAGS)
endif

.PHONY: all pdf compact supplement figures status check lint resolve clean distclean

all: check figures pdf compact

figures:
	$(FIG_CMD)

pdf: figures main.pdf supplement/supplement.pdf

compact: figures main_compact.pdf

supplement: figures supplement/supplement.pdf

main.pdf: main.tex preamble.tex macros.tex metrics_bindings.tex metrics_pending.tex references.bib \
          sections/*.tex figures/fig1_architecture.tex figures/fig3_mcp_protocol.tex \
          figures/generated/fig2_systems_efficiency.pdf \
          figures/generated/fig4_cocuration_study.pdf \
          figures/generated/fig5_recovery_dandi.pdf
	$(LATEXMK) -pdf -interaction=nonstopmode -halt-on-error main.tex

main_compact.pdf: main.tex preamble.tex macros.tex metrics_bindings.tex metrics_pending.tex references.bib \
                  sections/*.tex figures/fig1_architecture.tex figures/fig3_mcp_protocol.tex \
                  figures/generated/fig2_systems_efficiency.pdf \
                  figures/generated/fig4_cocuration_study.pdf \
                  figures/generated/fig5_recovery_dandi.pdf
	$(LATEXMK) -pdf -jobname=main_compact -interaction=nonstopmode -halt-on-error \
	  -pdflatex="$(PDFLATEX) %O '\def\SORRELCOMPACTVENUE{1}\input{%S}'" main.tex

supplement/supplement.pdf: supplement/supplement.tex preamble.tex macros.tex metrics_bindings.tex \
                           metrics_pending.tex references.bib \
                           figures/generated/figS1_representation_ablations.pdf \
                           figures/generated/figS2_idle_gap_sensitivity.pdf \
                           figures/generated/figS3_dandi_remote_profile.pdf
	cd supplement && $(LATEXMK) -pdf -interaction=nonstopmode -halt-on-error supplement.tex

status:
	$(PYTHON) scripts/resolve_metrics.py --status

check:
	$(PYTHON) scripts/resolve_metrics.py --check
	$(PYTHON) scripts/lint_latex.py

lint:
	$(PYTHON) scripts/lint_latex.py

resolve:
	@test -n "$(DATA_DIR)" || (echo "ERROR: set DATA_DIR=/path/to/json_receipts" >&2; exit 2)
	$(PYTHON) scripts/resolve_metrics.py --apply --data-dir "$(DATA_DIR)" --status

clean:
	rm -f *.aux *.bbl *.blg *.fdb_latexmk *.fls *.log *.out *.toc *.lof *.lot *.synctex.gz main.pdf main_compact.pdf
	rm -f supplement/*.aux supplement/*.bbl supplement/*.blg supplement/*.fdb_latexmk \
	      supplement/*.fls supplement/*.log supplement/*.out supplement/*.toc supplement/*.lof \
	      supplement/*.lot supplement/*.synctex.gz supplement/supplement.pdf

distclean: clean
	rm -f figures/generated/*.pdf
