# Build every standalone figure to its own SVG for the slides.
#   make figures  build all figure SVGs (also the default: make)
#   make clean    remove LaTeX build files (keeps the SVGs)
#   make serve    serve the slides in src/ with live reload (mkslides serve)
#
# Figure sources live in src/latex/, their SVGs in src/images/ and build files
# in src/latex/build/ (configured in src/latex/latexmkrc). Figures are compiled
# inside src/latex/ with XeLaTeX to .xdv, then converted with dvisvgm.
# Fonts are embedded in the SVG as WOFF2, so they render inside <img> tags.

LATEX_DIR := latex
IMG_DIR   := images

LATEXMK  := latexmk -interaction=nonstopmode -halt-on-error
DVISVGM  := dvisvgm --font-format=woff2 --exact-bbox
FIG_TEX  := $(filter-out $(LATEX_DIR)/icai-tikz.tex,$(wildcard $(LATEX_DIR)/*.tex))
FIG_SVG  := $(patsubst $(LATEX_DIR)/%.tex,$(IMG_DIR)/%.svg,$(FIG_TEX))

.PHONY: all figures serve clean

all: figures

figures: $(FIG_SVG)

$(IMG_DIR)/%.svg: $(LATEX_DIR)/%.tex $(LATEX_DIR)/icai-tikz.tex $(LATEX_DIR)/latexmkrc
	cd $(LATEX_DIR) && $(LATEXMK) $(notdir $<)
	cd $(LATEX_DIR) && $(DVISVGM) -o ../images/$*.svg build/$*.xdv

serve:
	uv run mkslides serve .

clean:
	cd $(LATEX_DIR) && latexmk -c $(notdir $(FIG_TEX))
