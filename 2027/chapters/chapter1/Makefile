# Build every standalone figure in latex/ to its own SVG in images/.
#   make figures  build all figure SVGs (also the default: make)
#   make clean    remove LaTeX build files (keeps the SVGs)
#
# Figure sources live in latex/, their SVGs in images/ and build files in
# latex/build/ (configured in latex/latexmkrc). Figures are compiled inside
# latex/ with XeLaTeX to .xdv, then converted with dvisvgm.
# Fonts are embedded in the SVG as WOFF2, so they render inside <img> tags.

LATEX_DIR := latex
IMG_DIR   := images

LATEXMK  := latexmk -interaction=nonstopmode -halt-on-error
DVISVGM  := dvisvgm --font-format=woff2 --exact-bbox
FIG_TEX  := $(filter-out $(LATEX_DIR)/icai-tikz.tex,$(wildcard $(LATEX_DIR)/*.tex))
FIG_SVG  := $(patsubst $(LATEX_DIR)/%.tex,$(IMG_DIR)/%.svg,$(FIG_TEX))

.PHONY: all figures clean

all: figures

figures: $(FIG_SVG)

$(IMG_DIR):
	mkdir -p $@

$(IMG_DIR)/%.svg: $(LATEX_DIR)/%.tex $(LATEX_DIR)/icai-tikz.tex $(LATEX_DIR)/latexmkrc | $(IMG_DIR)
	cd $(LATEX_DIR) && $(LATEXMK) $(notdir $<)
	cd $(LATEX_DIR) && $(DVISVGM) -o $(CURDIR)/$(IMG_DIR)/$*.svg build/$*.xdv

clean:
	cd $(LATEX_DIR) && latexmk -c $(notdir $(FIG_TEX))
