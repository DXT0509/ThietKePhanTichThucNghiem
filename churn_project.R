packages <- c(
  "tidyverse",
  "caret",
  "ranger",
  "car",
  "ggplot2",
  "corrplot"
)

for (pkg in packages) {
  if (!require(pkg, character.only = TRUE)) {
    install.packages(pkg)
    library(pkg, character.only = TRUE)
  }
}

# =========================
# 1. Thiet lap chung
# =========================

set.seed(1234)
DATA_PATH <- "mlc_churn (1).csv"

dir.create("results", showWarnings = FALSE)
dir.create("figures", showWarnings = FALSE)

# =========================
# 2. Doc du lieu
# =========================

data <- read.csv(DATA_PATH)

cat("===== DATA STRUCTURE =====\n")
print(str(data))

cat("\n===== CHURN DISTRIBUTION =====\n")
print(table(data$churn))
print(prop.table(table(data$churn)))

# =========================
# 3. Tien xu ly du lieu
# =========================

# Dat yes la positive class
data$churn <- factor(data$churn, levels = c("yes", "no"))

# Chuyen bien phan loai thanh factor
factor_cols <- c("state", "area_code", "international_plan", "voice_mail_plan")
for (col in factor_cols) {
  data[[col]] <- as.factor(data[[col]])
}

# =========================
# 4. Phan tich tuong quan va tao heatmap
# =========================

numeric_data <- data %>% select(where(is.numeric))
cor_matrix <- cor(numeric_data)

png("figures/correlation_heatmap.png", width = 1400, height = 1200, res = 160)
corrplot(
  cor_matrix,
  method = "color",
  type = "lower",
  tl.cex = 0.7,
  tl.col = "black",
  number.cex = 0.6,
  title = "Ma tran tuong quan giua cac bien dinh luong",
  mar = c(0, 0, 2, 0)
)
dev.off()

cat("\n===== HIGH CORRELATION VARIABLES SUGGESTED BY findCorrelation =====\n")
high_cor <- findCorrelation(cor_matrix, cutoff = 0.9, names = TRUE)
print(high_cor)

# =========================
# 5. Lua chon bien
# =========================

# Giu minutes, loai charge vi charge gan nhu duoc tinh truc tiep tu minutes
# Cac bien loai bo:
# total_day_charge, total_eve_charge, total_night_charge, total_intl_charge

data_model <- data %>%
  select(
    -total_day_charge,
    -total_eve_charge,
    -total_night_charge,
    -total_intl_charge
  )

# =========================
# 6. Ham tinh F1-score, positive class = yes
# =========================

f1_yes <- function(pred, truth) {
  pred <- factor(pred, levels = c("yes", "no"))
  truth <- factor(truth, levels = c("yes", "no"))
  
  cm <- table(pred, truth)
  
  tp <- cm["yes", "yes"]
  fp <- cm["yes", "no"]
  fn <- cm["no", "yes"]
  
  precision <- tp / (tp + fp)
  recall <- tp / (tp + fn)
  
  if (is.na(precision)) precision <- 0
  if (is.na(recall)) recall <- 0
  
  f1 <- 2 * precision * recall / (precision + recall)
  if (is.na(f1)) f1 <- 0
  
  return(as.numeric(f1))
}

# =========================
# 7. Ham train Random Forest bang ranger
# ranger co tham so max.depth dung voi yeu cau max_depth cua de
# =========================

train_rf <- function(train_data, max_depth_value) {
  if (is.na(max_depth_value)) {
    model <- ranger(
      churn ~ .,
      data = train_data,
      classification = TRUE,
      seed = 1234
    )
  } else {
    model <- ranger(
      churn ~ .,
      data = train_data,
      classification = TRUE,
      max.depth = max_depth_value,
      seed = 1234
    )
  }
  return(model)
}

# =========================
# 8. Ham chay repeated stratified k-fold
# Ket qua tra ve:
# - fold_details: F1 tung fold
# - repeat_results: moi repeat lay trung binh F1 cua cac fold
# =========================

run_repeated_kfold <- function(data, k, max_depth_value, repeats = 10) {
  
  fold_details <- data.frame()
  repeat_results <- data.frame()
  
  for (r in 1:repeats) {
    
    cat(
      "Dang chay: k =", k,
      "| max_depth =", ifelse(is.na(max_depth_value), "None", max_depth_value),
      "| repeat =", r, "\n"
    )
    
    set.seed(1234 + r)
    
    folds <- createFolds(
      y = data$churn,
      k = k,
      list = TRUE,
      returnTrain = FALSE
    )
    
    f1_values_in_repeat <- c()
    
    for (fold_id in seq_along(folds)) {
      
      test_index <- folds[[fold_id]]
      train_data <- data[-test_index, ]
      test_data <- data[test_index, ]
      
      model <- train_rf(train_data, max_depth_value)
      pred <- predict(model, data = test_data)$predictions
      
      f1 <- f1_yes(pred, test_data$churn)
      f1_values_in_repeat <- c(f1_values_in_repeat, f1)
      
      # File chi tiet tung fold, giong format cua ban ban
      fold_details <- rbind(
        fold_details,
        data.frame(
          repeat_id = r,
          fold = fold_id,
          k = k,
          max_depth = ifelse(is.na(max_depth_value), NA, max_depth_value),
          f1 = f1
        )
      )
    }
    
    # Moi repeat lay trung binh F1 cua cac fold
    repeat_results <- rbind(
      repeat_results,
      data.frame(
        repeat_id = r,
        k = k,
        max_depth = ifelse(is.na(max_depth_value), NA, max_depth_value),
        f1 = mean(f1_values_in_repeat)
      )
    )
  }
  
  return(list(
    fold_details = fold_details,
    repeat_results = repeat_results
  ))
}

# ============================================================
# A. THI NGHIEM CRD
# Yeu to: k = 3, 5, 10
# max_depth = None
# ============================================================

cat("\n\n================ CRD EXPERIMENT ================\n")

crd_3 <- run_repeated_kfold(data_model, k = 3, max_depth_value = NA, repeats = 10)
crd_5 <- run_repeated_kfold(data_model, k = 5, max_depth_value = NA, repeats = 10)
crd_10 <- run_repeated_kfold(data_model, k = 10, max_depth_value = NA, repeats = 10)

# Chi tiet tung fold: 30 + 50 + 100 = 180 dong
crd_fold_details <- bind_rows(
  crd_3$fold_details,
  crd_5$fold_details,
  crd_10$fold_details
)

# Ket qua trung binh theo repeat: 10 + 10 + 10 = 30 dong
crd_results <- bind_rows(
  crd_3$repeat_results,
  crd_5$repeat_results,
  crd_10$repeat_results
)

write.csv(crd_fold_details, "crd_fold_details.csv", row.names = FALSE)
write.csv(crd_results, "crd_results.csv", row.names = FALSE)

# =========================
# CRD: mean va khoang tin cay 95%
# =========================

crd_summary <- crd_results %>%
  group_by(k) %>%
  summarise(
    mean_f1 = mean(f1),
    sd_f1 = sd(f1),
    n = n(),
    se = sd_f1 / sqrt(n),
    ci95 = qt(0.975, df = n - 1) * se,
    lower = mean_f1 - ci95,
    upper = mean_f1 + ci95,
    .groups = "drop"
  )

write.csv(crd_summary, "crd_summary.csv", row.names = FALSE)

cat("\n===== CRD SUMMARY =====\n")
print(crd_summary)

# =========================
# CRD: Levene, lm, TukeyHSD
# =========================

crd_results$k <- as.factor(crd_results$k)

levene_crd <- leveneTest(f1 ~ k, data = crd_results)
cat("\n===== CRD LEVENE TEST =====\n")
print(levene_crd)
capture.output(levene_crd, file = "results/crd_levene.txt")

lm_crd <- lm(f1 ~ k, data = crd_results)
anova_crd <- anova(lm_crd)
cat("\n===== CRD LM SUMMARY =====\n")
print(summary(lm_crd))
cat("\n===== CRD ANOVA =====\n")
print(anova_crd)
capture.output(summary(lm_crd), anova_crd, file = "results/crd_lm.txt")

aov_crd <- aov(f1 ~ k, data = crd_results)
tukey_crd <- TukeyHSD(aov_crd)
cat("\n===== CRD TUKEY HSD =====\n")
print(tukey_crd)
capture.output(tukey_crd, file = "results/crd_tukey.txt")

# =========================
# CRD: Do thi
# =========================

p_crd_ci <- ggplot(crd_summary, aes(x = as.factor(k), y = mean_f1, group = 1)) +
  geom_line() +
  geom_point(size = 3) +
  geom_errorbar(aes(ymin = lower, ymax = upper), width = 0.12) +
  labs(
    title = "CRD: Mean F1-score with 95% CI",
    x = "Number of folds k",
    y = "Mean F1-score"
  ) +
  theme_minimal()

ggsave("figures/crd_mean_ci.png", p_crd_ci, width = 7, height = 5, dpi = 300)

p_crd_box <- ggplot(crd_results, aes(x = k, y = f1)) +
  geom_boxplot() +
  geom_jitter(width = 0.15, alpha = 0.6) +
  labs(
    title = "So sanh F1-score theo so fold k trong thi nghiem CRD",
    x = "So fold k",
    y = "F1-score"
  ) +
  theme_minimal()

ggsave("figures/crd_boxplot.png", p_crd_box, width = 7, height = 5, dpi = 300)

png("figures/crd_tukey_plot.png", width = 900, height = 700, res = 120)
plot(tukey_crd, las = 1)
dev.off()

# ============================================================
# B. THI NGHIEM CRFD
# Yeu to 1: k = 3, 5, 10
# Yeu to 2: max_depth = 3, 5, None
# ============================================================

cat("\n\n================ CRFD EXPERIMENT ================\n")

crfd_3_3 <- run_repeated_kfold(data_model, k = 3, max_depth_value = 3, repeats = 10)
crfd_3_5 <- run_repeated_kfold(data_model, k = 3, max_depth_value = 5, repeats = 10)
crfd_3_none <- run_repeated_kfold(data_model, k = 3, max_depth_value = NA, repeats = 10)

crfd_5_3 <- run_repeated_kfold(data_model, k = 5, max_depth_value = 3, repeats = 10)
crfd_5_5 <- run_repeated_kfold(data_model, k = 5, max_depth_value = 5, repeats = 10)
crfd_5_none <- run_repeated_kfold(data_model, k = 5, max_depth_value = NA, repeats = 10)

crfd_10_3 <- run_repeated_kfold(data_model, k = 10, max_depth_value = 3, repeats = 10)
crfd_10_5 <- run_repeated_kfold(data_model, k = 10, max_depth_value = 5, repeats = 10)
crfd_10_none <- run_repeated_kfold(data_model, k = 10, max_depth_value = NA, repeats = 10)

# Chi tiet tung fold: tong 540 dong
crfd_fold_details <- bind_rows(
  crfd_3_3$fold_details,
  crfd_3_5$fold_details,
  crfd_3_none$fold_details,
  crfd_5_3$fold_details,
  crfd_5_5$fold_details,
  crfd_5_none$fold_details,
  crfd_10_3$fold_details,
  crfd_10_5$fold_details,
  crfd_10_none$fold_details
)

# Ket qua trung binh theo repeat: 9 to hop * 10 repeat = 90 dong
crfd_results <- bind_rows(
  crfd_3_3$repeat_results,
  crfd_3_5$repeat_results,
  crfd_3_none$repeat_results,
  crfd_5_3$repeat_results,
  crfd_5_5$repeat_results,
  crfd_5_none$repeat_results,
  crfd_10_3$repeat_results,
  crfd_10_5$repeat_results,
  crfd_10_none$repeat_results
)

write.csv(crfd_fold_details, "crfd_fold_details.csv", row.names = FALSE)
write.csv(crfd_results, "crfd_results.csv", row.names = FALSE)

# =========================
# CRFD: mean va khoang tin cay 95%
# =========================

crfd_summary <- crfd_results %>%
  group_by(k, max_depth) %>%
  summarise(
    mean_f1 = mean(f1),
    sd_f1 = sd(f1),
    n = n(),
    se = sd_f1 / sqrt(n),
    ci95 = qt(0.975, df = n - 1) * se,
    lower = mean_f1 - ci95,
    upper = mean_f1 + ci95,
    .groups = "drop"
  )

write.csv(crfd_summary, "crfd_summary.csv", row.names = FALSE)

cat("\n===== CRFD SUMMARY =====\n")
print(crfd_summary)

# =========================
# CRFD: Levene, lm co tuong tac
# =========================

crfd_results$k <- as.factor(crfd_results$k)
crfd_results$max_depth <- factor(crfd_results$max_depth, levels = c("3", "5", NA))

# R factor voi NA khong hien level None, nen tao bien hien thi rieng
crfd_results$max_depth_label <- ifelse(is.na(crfd_results$max_depth), "None", as.character(crfd_results$max_depth))
crfd_results$max_depth_label <- factor(crfd_results$max_depth_label, levels = c("3", "5", "None"))
crfd_results$group <- interaction(crfd_results$k, crfd_results$max_depth_label)

levene_crfd <- leveneTest(f1 ~ group, data = crfd_results)
cat("\n===== CRFD LEVENE TEST =====\n")
print(levene_crfd)
capture.output(levene_crfd, file = "results/crfd_levene.txt")

lm_crfd <- lm(f1 ~ k * max_depth_label, data = crfd_results)
anova_crfd <- anova(lm_crfd)
cat("\n===== CRFD LM SUMMARY =====\n")
print(summary(lm_crfd))
cat("\n===== CRFD ANOVA =====\n")
print(anova_crfd)
capture.output(summary(lm_crfd), anova_crfd, file = "results/crfd_lm.txt")

# =========================
# CRFD: Do thi tuong tac va bar plot
# =========================

crfd_summary$max_depth_label <- ifelse(is.na(crfd_summary$max_depth), "None", as.character(crfd_summary$max_depth))
crfd_summary$max_depth_label <- factor(crfd_summary$max_depth_label, levels = c("3", "5", "None"))

p_interaction <- ggplot(
  crfd_summary,
  aes(
    x = as.factor(k),
    y = mean_f1,
    group = max_depth_label,
    linetype = max_depth_label
  )
) +
  geom_line() +
  geom_point(size = 3) +
  geom_errorbar(aes(ymin = lower, ymax = upper), width = 0.12) +
  labs(
    title = "Interaction plot giua k va max_depth",
    x = "So fold k",
    y = "F1-score trung binh",
    linetype = "max_depth"
  ) +
  theme_minimal()

ggsave("figures/crfd_interaction_plot.png", p_interaction, width = 7, height = 5, dpi = 300)

p_crfd_bar <- ggplot(
  crfd_summary,
  aes(
    x = as.factor(k),
    y = mean_f1,
    fill = max_depth_label
  )
) +
  geom_col(position = position_dodge(width = 0.8)) +
  geom_errorbar(
    aes(ymin = lower, ymax = upper),
    position = position_dodge(width = 0.8),
    width = 0.2
  ) +
  labs(
    title = "CRFD: Mean F1-score theo k va max_depth",
    x = "So fold k",
    y = "Mean F1-score",
    fill = "max_depth"
  ) +
  theme_minimal()

ggsave("figures/crfd_mean_bar.png", p_crfd_bar, width = 7, height = 5, dpi = 300)

# =========================
# 10. Hoan tat
# =========================

cat("\n\n===== DONE =====\n")
cat("Da tao cac file CSV chinh:\n")
cat("- crd_fold_details.csv    : chi tiet F1 tung fold cua CRD\n")
cat("- crfd_fold_details.csv   : chi tiet F1 tung fold cua CRFD\n")
cat("- crd_results.csv         : F1 trung binh theo repeat cua CRD, dung de phan tich thong ke\n")
cat("- crfd_results.csv        : F1 trung binh theo repeat cua CRFD, dung de phan tich thong ke\n")
cat("- crd_summary.csv         : mean, sd, CI 95% cua CRD\n")
cat("- crfd_summary.csv        : mean, sd, CI 95% cua CRFD\n")
cat("\nDa tao cac hinh trong folder figures/:\n")
cat("- correlation_heatmap.png\n")
cat("- crd_mean_ci.png\n")
cat("- crd_boxplot.png\n")
cat("- crd_tukey_plot.png\n")
cat("- crfd_interaction_plot.png\n")
cat("- crfd_mean_bar.png\n")
cat("\nDa tao output thong ke trong folder results/:\n")
cat("- crd_levene.txt\n")
cat("- crd_lm.txt\n")
cat("- crd_tukey.txt\n")
cat("- crfd_levene.txt\n")
cat("- crfd_lm.txt\n")
