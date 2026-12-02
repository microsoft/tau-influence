# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.
# Build the CAIS submission.
#
#   make          -- build main.pdf
#   make pages    -- build, check claims and report the body page count against the 9-page limit
#   make check    -- check generated macros, cited keys, data hashes and prose claims against the data
#   make clean    -- remove build artifacts
#
# References and appendices do not count toward the CAIS page limit, so `pages'
# reports the body count separately from the total.

LATEXMK := latexmk
MAIN    := main

.PHONY: all pages check clean

all: $(MAIN).pdf

# -g forces a rebuild. latexmk's own dependency database has been observed to
# skip a genuine edit when the write lands in the same second as the previous
# build, which silently leaves a stale PDF for the page and claim checks to
# inspect. Correctness matters more here than a few seconds of build time.
$(MAIN).pdf: $(MAIN).tex $(wildcard sections/*.tex) $(wildcard generated/*.tex) $(wildcard figures/*.png) references.bib
	$(LATEXMK) -g -pdf -interaction=nonstopmode -halt-on-error $(MAIN).tex

pages: $(MAIN).pdf check
	@python3 scripts/check_pages.py $(MAIN).pdf

check:
	@python3 scripts/check_claims.py

clean:
	$(LATEXMK) -C
	rm -f $(MAIN).bbl $(MAIN).run.xml
