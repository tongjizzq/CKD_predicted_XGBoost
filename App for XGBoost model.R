# 1. Load Required Packages####
# Ensure all dependent packages are installed
if (!require("xgboost")) install.packages("xgboost")
if (!require("shapviz")) install.packages("shapviz")
if (!require("caret")) install.packages("caret")
if (!require("pROC")) install.packages("pROC")
if (!require("dcurves")) install.packages("dcurves")
if (!require("neuralnet")) install.packages("neuralnet")
if (!require("lightgbm")) install.packages("lightgbm")
if (!require("glmnet")) install.packages("glmnet")

# Load all dependent packages
library(shiny)
library(xgboost)
library(ggplot2)
library(shapviz)
library(bslib)
library(dplyr)
library(caret)
library(pROC)
library(dcurves)
library(neuralnet)
library(lightgbm)
library(glmnet)


# 2. SHAP Visualization Function ####
shapviz.xgboost.Model <- function(object, X_pred, X = X_pred, collapse = NULL, ...) {
  if (!requireNamespace("xgboost", quietly = TRUE)) {
    stop("Package 'xgboost' is not installed. Please install it first.")
  }
  stopifnot(
    "X must be a matrix or data.frame (not xgb.DMatrix)" =
      is.matrix(X) || is.data.frame(X),
    "X_pred must be a matrix, data.frame, or xgb.DMatrix" =
      is.matrix(X_pred) || is.data.frame(X_pred) || inherits(X_pred, "xgb.DMatrix"),
    "X_pred must have column names" = !is.null(colnames(X_pred))
  )
  
  if (!inherits(X_pred, "xgb.DMatrix")) {
    X_pred <- xgb.DMatrix(data = as.matrix(X_pred))
  }
  
  shap_contrib <- predict(object, X_pred, predcontrib = TRUE)
  S <- shap_contrib[, -ncol(shap_contrib), drop = FALSE]
  baseline <- shap_contrib[1, ncol(shap_contrib)]
  colnames(S) <- colnames(X_pred)
  
  shapviz(S, X = X, baseline = baseline, collapse = collapse)
}


# 3. Horizontal Gauge Plot Function (Three Risk Intervals)####
plot_horizontal_gauge <- function(prob) {
  # Define risk intervals and colors
  if (prob <= 0.05) {
    fill_color <- "#8ac926"  # Green (Low Risk)
    risk_level <- "LOW RISK"
  } else if (prob <= 0.25) {
    fill_color <- "#ffca3a"  # Yellow (Medium Risk)
    risk_level <- "MEDIUM RISK"
  } else {
    fill_color <- "#ff595e"  # Red (High Risk)
    risk_level <- "HIGH RISK"
  }
  
  # Create data frame
  data <- data.frame(
    xmin = 0,
    xmax = 1,
    ymin = 0,
    ymax = 0.3  # Gauge height
  )
  
  # Plot horizontal gauge
  ggplot(data, aes(xmin = xmin, xmax = prob, ymin = ymin, ymax = ymax)) +
    # Plot gauge background
    geom_rect(aes(xmin = 0, xmax = 1, ymin = 0, ymax = 0.3), 
              fill = "#ecf0f1", color = "#bdc3c7", linewidth = 0.5) +
    # Plot gauge fill
    geom_rect(fill = fill_color, color = NA) +
    # Add cutoff reference lines (5% and 25%), limited to y=0 to y=0.38 range
    geom_segment(x = 0.05, xend = 0.05, y = 0, yend = 0.38,  # Only display between y=0 and 0.38
                 linetype = "dashed", color = "#406682", linewidth = 0.7) +
    geom_segment(x = 0.25, xend = 0.25, y = 0, yend = 0.38,  # Only display between y=0 and 0.38
                 linetype = "dashed", color = "#406682", linewidth = 0.7) +
    # Add cutoff labels
    annotate("text", x = 0.05, y = 0.41, 
             label = "5%", size = 4, color = "#7f8c8d", hjust = 0.5) +
    annotate("text", x = 0.25, y = 0.41, 
             label = "25%", size = 4, color = "#7f8c8d", hjust = 0.5) +
    # Add probability text
    annotate("text", x = prob, y = 0.15, 
             label = paste0(round(prob * 100, 2), "%"),
             size = 3.9, fontface = "bold", color = "black") +
    # Add 0% and 100% scales
    annotate("text", x = 0, y = -0.05, label = "0%", size = 4, color = "#7f8c8d") +
    annotate("text", x = 1, y = -0.05, label = "100%", size = 4, color = "#7f8c8d") +
    # Set axes and theme
    scale_x_continuous(limits = c(-0.1, 1.1), expand = c(0, 0)) +
    scale_y_continuous(limits = c(-0.1, 0.5), expand = c(0, 0)) +
    theme_void() +
    theme(
      plot.margin = unit(c(0.5, 0.5, 0.5, 0.5), "cm")
    )
  
  return(list(
    plot = last_plot(),
    risk_level = risk_level
  ))
}


# 4. Define User Interface (UI)####
# Define Shiny UI
ui <- fluidPage(
  theme = bslib::bs_theme(
    bg = "white", 
    fg = "#333333", 
    primary = "#2c3e50",
    base_font = font_google("Lato")
  ),
  tags$head(
    tags$style(HTML("
      .main-title {
        color: #2c3e50;
        font-weight: bold;
        text-align: center;
        margin: 20px 0 30px;
        font-size: 28px;
      }
      .description-box {
        background-color: #e8f4f8;
        padding: 15px 20px;
        border-radius: 8px;
        margin-bottom: 25px;
        border-left: 4px solid #3498db;
        box-shadow: 0 2px 10px rgba(0,0,0,0.05);
      }
      .description-title {
        color: #2980b9;
        font-weight: bold;
        margin-top: 0;
        margin-bottom: 10px;
      }
      .description-text {
        color: #34495e;
        line-height: 1.6;
      }
      .sidebar-panel {
        background-color: #ffffea;
        border-radius: 10px;
        box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        padding: 20px;
      }
      .prediction-btn {
        background-color: #3498db;
        color: white;
        border: none;
        padding: 10px 20px;
        font-size: 16px;
        font-weight: bold;
        border-radius: 5px;
        width: 100%;
        margin-top: 15px;
        transition: background-color 0.3s;
      }
      .prediction-btn:hover {
        background-color: #2980b9;
      }
      .results-panel {
        margin-top: 20px;
      }
      .prediction-results, .shap-plot {
        border-radius: 10px;
        box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        padding: 25px;
        margin-bottom: 20px;
      }
      .prediction-results {background-color: #fbe0e0;}
      .shap-plot {background-color: #fff0d4;}
      .result-title {
        color: #2c3e50;
        border-bottom: 2px solid #ecf0f1;
        padding-bottom: 10px;
        margin-bottom: 20px;
      }
      .shiny-input-container > label {
        color: #2c3e50;
        font-weight: 600;
        margin-bottom: 5px;
        display: block;
      }
      .gauge-container {
        display: flex;
        align-items: center;
        justify-content: center;
        margin: 20px 0;
      }
      .prediction-text {
        text-align: center;
        margin: 15px 0;
        font-size: 18px;
      }
      .gauge-title {
        text-align: center;
        font-size: 22px;
        font-weight: bold;
        color: #2c3e50;
        margin-bottom: 10px;
      }
      .risk-label {
        text-align: center;
        font-size: 18px;
        font-weight: bold;
        margin-top: 10px;
      }
      .low-risk { color: #4CAF50; }
      .medium-risk { color: #FFC107; }
      .high-risk { color: #F44336; }
    "))
  ),
  
  tags$h1(class = "main-title", "Predicting CKD in Community-Dwelling Older Adults with High Glycemic Status"),
  
  div(class = "description-box",
      tags$h3(class = "description-title", "About This Calculator"),
      p(class = "description-text", 
        "This calculator uses the XGBoost machine learning model to assess the risk of chronic kidney disease (CKD) based on 10 key indicators."),
      p(class = "description-text", 
        "Note: For reference only. Please consult a healthcare professional for diagnosis and treatment.")
  ),
  
  sidebarLayout(
    sidebarPanel(class = "sidebar-panel",
                 # Keep only the 10 variables included in the model
                 numericInput("Age", "Age (years)", value = 60, min = 18, max = 120),
                 numericInput("SBP", "Systolic Blood Pressure (mmHg)", value = 120, min = 80, max = 250),
                 numericInput("HbA1c", "Glycated Hemoglobin (%)", value = 6.5, min = 3, max = 20),
                 numericInput("Scr", "Serum Creatinine (μmol/L)", value = 65, min = 20, max = 200),
                 numericInput("UA", "Uric Acid (μmol/L)", value = 327, min = 100, max = 1000),
                 numericInput("Hb", "Hemoglobin (g/L)", value = 140, min = 50, max = 250),
                 numericInput("TG", "Triglycerides (mmol/L)", value = 1.5, min = 0, max = 20),
                 numericInput("HDL", "High-Density Lipoprotein (mmol/L)", value = 1.2, min = 0.3, max = 3),
                 numericInput("BMI", "Body Mass Index (kg/m²)", value = 24, min = 10, max = 60),
                 numericInput("BUN", "Blood Urea Nitrogen (mmol/L)", value = 5, min = 1, max = 30),
                 
                 actionButton("predictBtn", "Predict CKD Risk", class = "prediction-btn")
    ),
    
    mainPanel(class = "results-panel",
              div(class = "prediction-results",
                  h3(class = "result-title", "Prediction Results"),
                  # Horizontal gauge container
                  div(class = "gauge-title", "Risk Assessment"),
                  div(class = "gauge-container",
                      plotOutput("probabilityGauge", width = "500px", height = "150px")
                  ),
                  # Risk level label
                  div(class = "risk-label",
                      textOutput("riskLabel")
                  ),
                  # Prediction text results
                  div(class = "prediction-text",
                      htmlOutput("predictionResult")
                  )
              ),
              div(class = "shap-plot",
                  h3(class = "result-title", "SHAP Feature Contribution Plot"),
                  plotOutput("shapForcePlot", height = "400px")
              )
    )
  )
)




# 5. Shiny Server####

server <- function(input, output) {
  # Load pre-trained model
  xgb_model_default <- readRDS("xgb_model_default.rds")
  
  
  
  predictCKD <- function() {
    # Use only the 10 variables included in the model
    new_data <- data.frame(
      Age = input$Age,
      SBP = input$SBP,
      HbA1c = input$HbA1c,
      Scr = input$Scr,
      UA = input$UA,
      Hb = input$Hb,
      TG = input$TG,
      HDL = input$HDL,
      BUN = input$BUN,
      BMI = input$BMI,
      check.names = FALSE  # Ensure column names match the model exactly
    )
    new_data <- new_data[, xgb_model_default$feature_names, drop = FALSE]
    X_features <- as.matrix(new_data)
    dtrain <- xgb.DMatrix(data = X_features)
    
    pred_prob <- predict(xgb_model_default, dtrain)
    pred_label <- ifelse(pred_prob > 0.25, "CKD Positive", "CKD Negative")
    
    return(list(
      probability = pred_prob,
      label = pred_label,
      data = new_data
    ))
  }
  
  observeEvent(input$predictBtn, {
    prediction <- predictCKD()
    
    # Text results
    output$predictionResult <- renderUI({
      HTML(paste0(
        "CKD Prediction Probability: <strong>", round(prediction$probability * 100, 2), "%</strong><br>",
        "Prediction Result (Threshold: 25%): <strong>", prediction$label, "</strong>"
      ))
    })
    
    # Risk label
    output$riskLabel <- renderText({
      if (prediction$probability <= 0.05) {
        "LOW RISK"
      } else if (prediction$probability <= 0.25) {
        "MEDIUM RISK"
      } else {
        "HIGH RISK"
      }
    })
    
    # Horizontal gauge
    output$probabilityGauge <- renderPlot({
      gauge_result <- plot_horizontal_gauge(prediction$probability)
      gauge_result$plot
    })
    
    # SHAP plot
    output$shapForcePlot <- renderPlot({
      shp <- shapviz.xgboost.Model(
        object = xgb_model_default,
        X_pred = prediction$data,
        X = prediction$data
      )
      
      sv_force(shp, row_id = 1) +
        theme_void() +
        scale_fill_manual(values = c("#ff8696", "#bbe6dd")) +
        labs(title = "Feature Contribution to CKD Risk Prediction") +
        theme(
          plot.title = element_text(hjust = 0.5, size = 14, face = "bold", color = "#2c3e50"),
          axis.title = element_text(face = "bold", size = 11, color = "#34495e"),
          plot.margin = unit(c(0.8, 0.8, 0.8, 0.8), "cm"),
          legend.position = "none"
        )
    })
  })
}


# 6. Run the App####
shinyApp(ui = ui, server = server)