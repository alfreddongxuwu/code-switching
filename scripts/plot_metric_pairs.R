#!/usr/bin/env Rscript
# Reproduce three two-panel vector PDFs using base R only.
# Run from any directory: Rscript --vanilla path/to/plot_metric_pairs.R
# Optional first argument: output directory. Full-precision metric exports
# are the inputs. All pairs use the same palette and one shared legend per pair.

script_arg <- grep("^--file=", commandArgs(FALSE), value = TRUE)
if (length(script_arg) != 1L) stop("Run this file with Rscript.")
script_path <- normalizePath(sub("^--file=", "", script_arg), mustWork = TRUE)
project_dir <- dirname(dirname(script_path))
output_args <- commandArgs(TRUE)
if (length(output_args) > 1L) stop("Expected at most one output directory.")
output_dir <- if (length(output_args)) output_args[[1L]] else file.path(
  project_dir, "outputs", "figures"
)
if (!capabilities("cairo")) stop("This script needs R's Cairo PDF device.")

source_order <- c("human", "gemma", "qwen", "llama", "deepseek", "gpt")
source_labels <- c("Human", "Gemma", "Qwen", "Llama", "DeepSeek", "GPT")
source_colors <- c("#000000", "#5470A8", "#DCA36D", "#689D8B", "#B76D76", "#8B83AD")
source_shapes <- c("circle", "square", "triangle_up", "diamond", "triangle_down", "star")
metric_specs <- list(
  m_index = list(title = "M-Index", ticks = seq(0.1, 0.8, 0.1), digits = 1L, limits = c(0, 1)),
  i_index = list(title = "I-Index", ticks = seq(0.1, 0.3, 0.05), digits = 2L, limits = c(0, 1)),
  burstiness = list(title = "Burstiness", ticks = seq(-0.4, 0.1, 0.1), digits = 1L, limits = c(-1, 1)),
  span_entropy = list(title = "Span Entropy", ticks = seq(1, 4, 0.5), digits = 1L, limits = c(0, Inf)),
  mean_english_span_length = list(
    title = "English Span Length", ticks = seq(1, 4, 0.5), digits = 1L, limits = c(0, Inf)
  ),
  single_word_english_span_proportion = list(
    title = "Single-Word Span Ratio", ticks = seq(0.4, 0.8, 0.1), digits = 1L, limits = c(0, 1)
  )
)
# Human black; Gemma blue; Qwen orange/tan; Llama green; DeepSeek rose; GPT purple.
groups <- list(
  list(
    file = "metrics_01_02.pdf", metrics = c("m_index", "i_index"), title_size = 13.5,
    colors = source_colors
  ),
  list(
    file = "metrics_03_04.pdf", metrics = c("burstiness", "span_entropy"), title_size = 13.5,
    colors = source_colors
  ),
  list(
    file = "metrics_05_06.pdf", metrics = c("mean_english_span_length", "single_word_english_span_proportion"), title_size = 13.5,
    colors = source_colors
  )
)

# Preserve the physical panel height, horizontal distances, and outer padding.
reference_height_pt <- 4.8 * 72
vertical_layout <- list(
  panel_height_pt = reference_height_pt * 0.69,
  title_gap_pt = reference_height_pt * 0.055,
  axis_gap_pt = reference_height_pt * 0.055 / 2,
  legend_gap_pt = reference_height_pt * 0.09,
  bottom_padding_pt = reference_height_pt * 0.075,
  top_padding_pt = reference_height_pt * 0.035
)
figure_height_pt <- sum(unlist(vertical_layout))

read_export <- function(filename) {
  read.csv(file.path(project_dir, "outputs", "metric_comparisons", filename),
           stringsAsFactors = FALSE, fileEncoding = "UTF-8-BOM")
}
sentence <- read_export("sentence_summary.csv")
corpus <- read_export("corpus_metrics.csv")
select_metric <- function(dat, metric_id, value_column) {
  required <- c("metric", "family", "model", "n_valid", value_column)
  if (!all(required %in% names(dat))) stop("Missing columns in metric export.")
  dat <- dat[dat$metric == metric_id, required, drop = FALSE]
  if (nrow(dat) != 6L || anyDuplicated(dat$family) ||
      !setequal(dat$family, source_order)) stop("Expected six sources for ", metric_id)
  dat <- dat[match(source_order, dat$family), , drop = FALSE]
  if (any(!is.finite(dat[[value_column]]))) stop("Nonfinite values in ", metric_id)
  dat
}
metric_values <- lapply(names(metric_specs), function(metric_id) {
  ss <- select_metric(sentence, metric_id, "sentence_mean")
  cc <- select_metric(corpus, metric_id, "corpus_value")
  if (!identical(ss$model, cc$model) || !identical(ss$n_valid, cc$n_valid)) {
    stop("Sentence and corpus sources or sample counts differ for ", metric_id)
  }
  values <- cbind(ss$sentence_mean, cc$corpus_value)
  dimnames(values) <- list(source_labels, c("Sentence", "Corpus"))
  spec <- metric_specs[[metric_id]]
  if (any(values < spec$limits[1L] | values > spec$limits[2L]) ||
      any(values < min(spec$ticks) | values > max(spec$ticks))) {
    stop("Values outside the permitted range or plotting limits for ", metric_id)
  }
  values
})
names(metric_values) <- names(metric_specs)

# Identical physical marker sizes in both panels and the legend; no outlines.
draw_marker <- function(x, y, shape, color, size_pt = 9.6) {
  rx <- size_pt / 2 / 72 / grDevices::dev.size("in")[[1L]]
  ry <- size_pt / 2 / 72 / grDevices::dev.size("in")[[2L]]
  if (shape == "circle") {
    grid::grid.circle(x, y, r = grid::unit(size_pt / 2, "points"),
                      gp = grid::gpar(fill = color, col = NA))
    return(invisible(NULL))
  }
  coords <- switch(shape,
    square = list(x = c(-1, 1, 1, -1) * 0.86, y = c(-1, -1, 1, 1) * 0.86),
    triangle_up = list(x = c(0, -1, 1), y = c(1.1, -0.55, -0.55)),
    diamond = list(x = c(0, 1, 0, -1), y = c(1.25, 0, -1.25, 0)),
    triangle_down = list(x = c(0, -1, 1), y = c(-1.1, 0.55, 0.55)),
    star = {
      angles <- pi / 2 + (0:9) * pi / 5
      radii <- rep(c(1.22, 0.53), 5)
      list(x = cos(angles) * radii, y = sin(angles) * radii)
    },
    stop("Unknown marker shape.")
  )
  grid::grid.polygon(x + coords$x * rx, y + coords$y * ry,
                     gp = grid::gpar(fill = color, col = NA))
}

draw_pair <- function(group) {
  grid::grid.newpage()
  grid::pushViewport(grid::viewport(gp = grid::gpar(fontsize = 10.5)))
  page_width_pt <- grDevices::dev.size("in")[[1L]] * 72
  page_height_pt <- grDevices::dev.size("in")[[2L]] * 72
  legend_y <- vertical_layout$bottom_padding_pt / page_height_pt
  axis_label_y <- legend_y + vertical_layout$legend_gap_pt / page_height_pt
  bottom <- axis_label_y + vertical_layout$axis_gap_pt / page_height_pt
  top <- bottom + vertical_layout$panel_height_pt / page_height_pt
  title_y <- top + vertical_layout$title_gap_pt / page_height_pt
  for (panel in seq_along(group$metrics)) {
    metric_id <- group$metrics[[panel]]
    spec <- metric_specs[[metric_id]]
    values <- metric_values[[metric_id]]
    # Each frame uses 35 / 55 / 35 pt horizontal distances.
    frame_left_pt <- 31 + (panel - 1L) * 165
    frame_left <- frame_left_pt / page_width_pt
    left <- (frame_left_pt + 35) / page_width_pt
    right <- (frame_left_pt + 90) / page_width_pt
    frame_right <- (frame_left_pt + 125) / page_width_pt
    y_map <- function(y) bottom + (y - min(spec$ticks)) / diff(range(spec$ticks)) * (top - bottom)

    grid::grid.text(spec$title, x = (frame_left + frame_right) / 2, y = title_y,
                    gp = grid::gpar(fontsize = group$title_size, col = "#202020"))
    for (tick in spec$ticks) {
      yy <- y_map(tick)
      grid::grid.lines(c(frame_left, frame_right), c(yy, yy),
                       gp = grid::gpar(col = "#CCCCCC", lwd = 0.6))
      tick_label <- sprintf(paste0("%.", spec$digits, "f"), if (abs(tick) < 1e-12) 0 else tick)
      grid::grid.text(tick_label, x = frame_left - 6 / page_width_pt, y = yy, just = "right",
                      gp = grid::gpar(fontsize = 10.5, col = "#202020"))
    }
    for (xx in c(left, right)) {
      grid::grid.lines(c(xx, xx), c(bottom, top),
                       gp = grid::gpar(col = "#CCCCCC", lwd = 0.6))
    }
    for (i in seq_along(source_order)) {
      grid::grid.lines(c(left, right), y_map(values[i, ]),
                       gp = grid::gpar(col = group$colors[[i]], lwd = 0.8,
                                       lty = "44", lineend = "round"))
    }
    # Exact data positions are retained, including closely overlapping values.
    for (i in seq_along(source_order)) {
      for (j in 1:2) {
        draw_marker(c(left, right)[[j]], y_map(values[i, j]), source_shapes[[i]], group$colors[[i]])
      }
    }
    grid::grid.polygon(x = c(frame_left, frame_right, frame_right, frame_left),
                       y = c(bottom, bottom, top, top),
                       gp = grid::gpar(fill = NA, col = "#BBBBBB", lwd = 1, linejoin = "round"))
    grid::grid.text(c("Sentence", "Corpus"), x = c(left, right), y = axis_label_y,
                    gp = grid::gpar(fontsize = 10.5, col = "#202020"))
  }

  label_widths_pt <- grid::convertWidth(grid::stringWidth(source_labels), "inches", valueOnly = TRUE) * 72
  item_widths_pt <- 4.8 + 8.5 + label_widths_pt
  # Keep the enlarged text and all six markers within the page.
  item_gap_pt <- min(16, (page_width_pt - sum(item_widths_pt) - 24) / 5)
  legend_width_pt <- sum(item_widths_pt) + 5 * item_gap_pt
  item_left_pt <- (page_width_pt - legend_width_pt) / 2
  for (i in seq_along(source_order)) {
    marker_x <- (item_left_pt + 4.8) / page_width_pt
    draw_marker(marker_x, legend_y, source_shapes[[i]], group$colors[[i]])
    grid::grid.text(source_labels[[i]], x = marker_x + 8.5 / page_width_pt,
                    y = legend_y, just = "left", gp = grid::gpar(fontsize = 10.5, col = "#202020"))
    item_left_pt <- item_left_pt + item_widths_pt[[i]] + item_gap_pt
  }
  grid::popViewport()
}

dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)
for (group in groups) {
  output_pdf <- file.path(output_dir, group$file)
  # Two 125 pt panels, a 40 pt inter-panel gap, and 31 pt on each outer side.
  grDevices::cairo_pdf(output_pdf, width = 352 / 72, height = figure_height_pt / 72,
                       pointsize = 10.5, onefile = TRUE, bg = "white", fallback_resolution = 600)
  tryCatch(draw_pair(group), finally = grDevices::dev.off())
  cat("Created: ", basename(output_pdf), "\n", sep = "")
  for (metric_id in group$metrics) {
    cat("\n", metric_specs[[metric_id]]$title, "\n", sep = "")
    print(round(metric_values[[metric_id]], 6))
  }
}
