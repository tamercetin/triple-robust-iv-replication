VECTOR RE-EXPORT OF MAIN FIGURES 3 AND 7

Run from any working directory:
    python3 make_vector_figures.py

The script writes mar_instrument_alignment.pdf and
public_release_conditional_coverage.pdf to ../../figures/ and PNG previews to
previews/. It reads only the bundled archived summaries and population ceilings.
No simulation, estimation, confidence-interval calculation, or empirical
aggregation is rerun. The alignment intervals retain the original 1.96*MCSE
formula; the coverage plot uses the stored Wilson endpoints verbatim.

input_provenance.json identifies the exact archive members and hashes.
original_code/ contains the complete original plotting programs for inspection;
they are not executed by this re-export script. figure_provenance.json records
all plotted point values and interval inputs. verify_vector_figures.py checks
those values independently against the CSVs and checks vector/font properties.

The four panels and all displayed data series, reference lines and uncertainty
bars are preserved. Typography, grayscale styling, spacing and short labels are
adapted to the existing manuscript presentation. The canvas is 6 inches wide;
9.6-point ordinary text remains 9.216 points when included at .96 of the JMLR
6-inch text block. Fonts are embedded and text remains searchable. There are
no raster images or unused Helvetica resources in either new PDF.

Dependencies: Python 3, NumPy, pandas, Matplotlib; verification additionally
uses PyMuPDF and Poppler pdffonts.
