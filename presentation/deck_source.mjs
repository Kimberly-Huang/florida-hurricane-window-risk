// Editable slide authoring callbacks for the course presentation.
// Use addSlides in an Artifact Session with the supplied presentation facade.
const C={navy:'#112f40',teal:'#087b73',muted:'#526973',pale:'#edf5f3',white:'#ffffff',line:'#cfdddf',orange:'#ad4e2a'};
const REPO='https://github.com/Kimberly-Huang/florida-hurricane-window-risk';
function txt(s,text,x,y,w,h,size=30,color=C.navy,bold=false){
 const q=s.shapes.add({geometry:'textbox',position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:'none',width:0}});
 q.text=text;q.text.style={fontFamily:'Arial',fontSize:size,color,bold};return q;
}
function base(p,title,n,notes){const s=p.slides.add({width:1280,height:720});s.background.fill=C.white;txt(s,title,64,48,1152,100,46,C.navy,true);txt(s,String(n),1170,664,46,30,18,C.muted);s.speakerNotes.text=notes;return s;}
function table(s,values,widths,y=180,height=380,font=28){
 const t=s.tables.add({rows:values.length,columns:values[0].length,left:64,top:y,width:1152,height,columnWidths:widths,values});
 t.borders.assign({fill:C.line,width:1});
 t.cells.block({row:0,column:0,rowCount:values.length,columnCount:values[0].length}).assign({fill:C.white,textStyle:{fontFamily:'Arial',fontSize:font,color:C.navy},margins:{left:14,right:12,top:10,bottom:10}});
 t.cells.block({row:0,column:0,rowCount:1,columnCount:values[0].length}).assign({fill:C.pale,textStyle:{fontFamily:'Arial',fontSize:font,bold:true,color:C.teal}});return t;
}
function bars(s,categories,values){return s.charts.add('bar',{position:{left:64,top:176,width:1140,height:370},categories,series:[{name:'Average absolute error (knots)',values,fill:C.teal}],hasLegend:false,barOptions:{direction:'bar',grouping:'clustered',gapWidth:70},dataLabels:{showValue:true,position:'outEnd',numberFormatCode:'0.00',textStyle:{fontSize:26,typeface:'Arial',bold:true}},xAxis:{minimumScale:0,maximumScale:13,numberFormatCode:'0',textStyle:{fontSize:24,typeface:'Arial'},majorGridlines:{fill:C.line,width:1}},yAxis:{textStyle:{fontSize:26,typeface:'Arial'}},chartFill:C.white,plotAreaFill:C.white});}
export async function addSlides({presentation,input}){
 const p=presentation;
 if(input.cleanBlank){const empty=p.slides.items.filter(s=>s.shapes.items.length===0&&s.charts.items.length===0&&s.tables.items.length===0);for(const s of empty)p.slides.delete(s.id);}
 for(const n of input.numbers){let s;
 switch(n){
 case 1:
  s=p.slides.add({width:1280,height:720});s.background.fill='#112f40';
  txt(s,'Hurricane Wind Lab',72,130,1136,100,64,C.white,true);
  txt(s,'Compact deep learning for\n24-hour hurricane intensity forecasts',72,254,1136,150,42,C.white);
  txt(s,'Kimberly Huang\nColumbia University\nSTAT UN3108 Applied Deep Learning and AI',72,510,1136,120,27,'#beded9');
  s.speakerNotes.text='25 seconds. This individual course project studies a compact multilayer perceptron for 24-hour tropical cyclone intensity change. It reimplements Xu et al. (2021), then tests network size and PCA compression. The live demonstration uses archived cases, not current weather.';break;
 case 2:
  s=base(p,'The question: tomorrow’s wind speed',n,'45 seconds. The target is the change in maximum sustained wind over the next 24 hours, in knots. One knot is about 1.15 mph. This is a regression problem for existing storms. The source is Xu et al. (2021), Weather and Forecasting 36, 1453–1470, https://doi.org/10.1175/WAF-D-20-0104.1. I investigate Figure 2 and Table 5, then add a controlled size and PCA experiment. The published 8.22-knot MAE uses 828 matched cases. Our evaluation uses 1,348 archive cases, so I do not claim to beat their paper score.');
  txt(s,'Predict the change in strongest sustained wind over 24 hours.',64,173,1152,100,38);
  txt(s,'Published starting point',64,310,500,50,30,C.teal,true);
  txt(s,'Xu et al. (2021)\nMLP with 121 SHIPS predictors\nFigure 2 and Table 5',64,370,540,175,30);
  txt(s,'My controlled investigation',694,310,520,50,30,C.teal,true);
  txt(s,'Can a smaller network retain skill?\nDoes PCA compression help?\nWhere do the forecasts fail?',694,370,520,190,30);
  txt(s,'The task predicts wind change. Local impacts and landfall require additional information.',64,602,1150,55,24,C.muted);break;
 case 3:
  s=base(p,'Separate years for training and testing',n,'60 seconds. Each row is a storm at one forecast issue time. The authors release four tables with 121 selected predictors and 24-hour wind change. Development uses 56,562 rows through 2016. The 793 operational validation rows in 2017 and 2018 choose epochs and ridge alpha. Final fitting uses the full training archive through 2018, including additional reanalysis records, so it is not simply development plus operational validation. Test years are 2019 and 2020. Imputation, scaling and PCA fit on training data only. One duplicate is removed and two invalid distance values are imputed. Source tables were already filled upstream. Sources: data/source_manifest.json, results/split_summary.csv, results/data_audit.json, https://doi.org/10.5281/zenodo.4784610.');
  table(s,[['Stage','Years','Cases','Purpose'],['Development','1982–2016','56,562','Learn model weights'],['Validation','2017–2018','793','Choose epochs and settings'],['Final fitting','1982–2018','58,995','Refit selected models'],['Test','2019–2020','1,348','Measure unseen-year error']],[290,225,185,452],176,350,28);
  txt(s,'121 inputs describe the storm, atmosphere and ocean.',64,561,1152,48,30,C.teal,true);
  txt(s,'One case is one forecast time. Several cases can belong to the same storm.',64,620,1152,38,24,C.muted);break;
 case 4:
  s=base(p,'Two hidden layers, three trained members',n,'60 seconds. Each compact model has two hidden layers of 128 neurons and a linear output layer. That means three trainable dense layers. The input is not counted as a trainable layer. The first hidden activation is sigmoid and the second is ReLU, preserving the paper activation sequence. The paper uses 2,048 units per hidden layer. We independently train seeds 7, 23 and 42 and average their outputs. This is an ensemble, not three additional layers. One compact member has 32,257 parameters, with 96,771 across the ensemble. The paper-width model has 4,448,257 parameters and one seed. Sources: code/train_models.py, config/experiment.json, results/resource_summary.csv.');
  const nodes=[['121 inputs','Weather information'],['128 units','Sigmoid'],['128 units','ReLU'],['1 output','Wind change (knots)']];
  nodes.forEach(([a,b],i)=>{const x=64+i*300;s.shapes.add({geometry:'rect',position:{left:x,top:215,width:250,height:115},fill:i===3?C.teal:C.pale,line:{fill:C.line,width:1}});txt(s,a,x+15,240,220,50,34,i===3?C.white:C.navy,true);txt(s,b,x,350,270,65,26,C.muted);if(i<3)txt(s,'›',x+263,240,32,50,42,C.teal);});
  txt(s,'2 hidden layers + 1 output layer = 3 learned dense layers',64,460,1152,60,32,C.teal,true);
  txt(s,'Train three members independently, then average their predictions.',64,534,1152,60,30);
  txt(s,'32,257 parameters per member. Paper-width comparison: 4,448,257 parameters.',64,614,1152,40,24,C.muted);break;
 case 5:
  s=base(p,'Training settings and measured time',n,'60 seconds. The learning task minimizes mean absolute error using Adam. Compact learning rate is 0.001 and batch size is 256. There is a maximum budget of 80 epochs with validation early stopping, patience 10 and minimum improvement threshold 0.05 knots. Selected compact raw epochs are 22, 13 and 19 for seeds 7, 23 and 42. Final fits use those fixed counts. The recorded platform is arm64 CPU, four threads, no GPU. Sum of all 20 neural fitting calls is 958.47 seconds or 15.97 minutes. The raw compact ensemble development plus final fitting is 26.54 seconds. Final fitting alone is 9.07 seconds. Do not say the compact model took 16 minutes. Timings exclude acquisition, preprocessing and evaluation. Sources: results/training_summary.json, results/runtime.json and per-run JSON records.');
  txt(s,'Loss\nOptimizer\nBatch size\nCompact learning rate\nStopping\nHardware',64,180,370,390,30,C.muted);
  txt(s,'Mean absolute error\nAdam\n256 cases\n0.001\nValidation, maximum 80 epochs\nCPU, 4 threads, no GPU',435,180,755,390,30);
  txt(s,'26.5 seconds',64,499,550,68,48,C.teal,true);txt(s,'Raw compact ensemble\nDevelopment + final fitting',64,570,530,85,27);
  txt(s,'16.0 minutes',695,499,520,68,48,C.teal,true);txt(s,'Complete neural experiment\n20 fitting runs across all variants',695,570,520,85,27);break;
 case 6:
  s=base(p,'The compact model improves on a simple baseline',n,'55 seconds. MAE means average absolute error, so smaller is better. All four bars use the same 1,348 test cases. Persistence gives 10.54 knots, ridge 9.65, paper-width 7.94 and the compact ensemble 7.74. The compact minus ridge difference is minus 1.92 knots with paired 95 percent interval minus 2.54 to minus 1.34. The paper minus compact difference is 0.20 with interval minus 0.06 to 0.48, so their accuracy difference is not clearly resolved. Compact ensembles use three seeds, paper width one. The published paper score is a different cohort. Sources: results/comparison.csv and results/paired_comparisons.csv.');
  bars(s,['No change','Ridge regression','Paper-width MLP','Compact MLP'],[10.5368,9.6523,7.9406,7.7372]);
  txt(s,'Average absolute error in knots. Lower is better.',64,556,1152,48,28,C.muted);
  txt(s,'7.74 knots ≈ 8.9 mph average error',64,612,1140,54,36,C.teal,true);break;
 case 7:
  s=base(p,'Compressing the inputs reduced forecast skill',n,'50 seconds. This is the main controlled extension beyond architectural reimplementation. The compact hidden widths, optimizer, learning rate and seeds are held fixed while the representation changes. Three PCA components retain 39.1 percent of input variance and have 11.04-knot MAE. Twenty components retain 80.6 percent and have 9.65-knot MAE. All 121 inputs have 7.74. PCA does not see the prediction target. A low-variance direction can still matter for forecasting. This is evidence for this architecture and training budget, not proof PCA always fails. Sources: results/resource_summary.csv, results/comparison.csv.');
  table(s,[['Inputs to compact network','Variance retained','Test MAE'],['All 121 variables','100%','7.74 kt'],['3 PCA summaries','39.1%','11.04 kt'],['20 PCA summaries','80.6%','9.65 kt']],[620,270,262],180,330,30);
  txt(s,'Preserving input variation does not guarantee preserving predictive information.',64,565,1140,95,36,C.teal,true);break;
 case 8:
  s=base(p,'Average accuracy hides difficult cases',n,'55 seconds. Rapid intensification is observed wind change of at least 30 knots in 24 hours. There are 53 such initializations in the full test cohort. Using the same threshold on the main model prediction finds only 12, or 22.6 percent. These are cases, not 53 separate hurricanes. The Delta example is selected after inspecting results from the storm with maximum average error among non-invest IDs with at least eight records. At 12 UTC October 5 2020, initial wind is 35 knots, predicted increase 15.78, and archive increase 60. The predicted future wind is 50.78 versus 95 observed. The demo will show this limitation. Sources: results/rapid_intensification.csv, results/test_predictions.csv, results/case_selection.json.');
  txt(s,'12 / 53',64,190,620,135,94,C.orange,true);txt(s,'rapid-intensification cases identified\nby the main model at a 30-knot trigger',64,340,650,125,31);
  txt(s,'Delta, 5 October 2020\n12:00 UTC',815,180,385,100,31,C.navy,true);
  txt(s,'Predicted increase\n+15.8 kt\n\nArchived increase\n+60.0 kt',815,310,385,260,30,C.orange);
  txt(s,'A useful average score does not make this an operational warning system.',64,596,1140,66,31,C.navy,true);break;
 case 9:
  s=base(p,'Live demo: predict, reveal, compare',n,'About 90 seconds. Open https://hurricane-wind-lab.vercel.app. Local fallback: http://127.0.0.1:8767. Click the strengthening example: initial 55 knots, predicted next-day 64.7, then reveal 60.0. Click Delta: predicted next-day 50.8, reveal 95.0. If time permits click weakening: initial 55, forecast 26.4, outcome 25.0. Presets run the actual three-network ensemble. Outcomes are not model inputs. These are illustrative selected timestamps, not a representative sample. If the browser is unavailable, the appendix table reproduces all three cases. Source: site/public/assets, verified across all 1,348 archived cases.');
  txt(s,'Choose a built-in case',64,190,1100,70,42,C.teal,true);txt(s,'Run the model on the archived weather',64,295,1100,70,38);txt(s,'Reveal the outcome and inspect the error',64,400,1100,70,38);
  txt(s,'https://hurricane-wind-lab.vercel.app',64,540,1100,65,36,C.navy,true);txt(s,'Actual browser inference. Historical 2019–2020 inputs. Runs in your browser.',64,621,1145,40,24,C.muted);break;
 case 10:
  s=base(p,'What this project contributes',n,'45 seconds. The conclusion is threefold. First, a compact MLP learns useful intensity relationships with far fewer parameters, though its small accuracy difference from paper width is not resolved. Second, PCA compression loses forecast skill under our controlled setup. Third, error cases and human review workload matter alongside average error. The practical value today is reproducible research, teaching and evaluating a possible analyst review workflow. New seasons, matched official guidance and actual reviewer workloads are necessary before operational use. The code, report and browser demonstration are public in the linked repository.');
  txt(s,'A smaller network retains useful forecast skill.',64,193,1150,95,38,C.teal,true);
  txt(s,'PCA compression can discard information the forecast needs.',64,320,1150,95,36);
  txt(s,'Real value requires understanding errors and review workload.',64,450,1150,95,36);
  txt(s,'Next: new seasons, matched official forecasts and real-user evaluation.',64,582,1150,72,28,C.muted);break;
 case 11:
  s=base(p,'Backup: training questions',n,'Use only during questions. Epoch counts come from logged records, not estimates. The hidden architecture is shallow compared with modern foundation models, but it is a multilayer neural network consistent with the chosen paper and suitable for tabular storm data. We did not test an LSTM, CNN or Transformer and cannot claim they would be worse. The maximum budget is not the actual number of epochs. Model weights are refitted after epoch selection. Full experiment timing includes both development and final runs. Source: results/training_summary.json.');
  table(s,[['Common question','Answer'],['How many layers?','2 hidden + 1 output = 3 dense layers'],['How many neurons?','128 in each hidden layer'],['How many epochs?','Final raw members: 22, 13, 19'],['Why three members?','Average independently trained seeds'],['How long did final fitting take?','9.07 seconds for the three raw members'],['GPU needed?','No. Recorded CPU run uses 4 threads']],[450,702],165,462,27);break;
 case 12:
  s=base(p,'Backup: review workload',n,'Use during questions about practical value. This is a separate exploratory experiment using a frozen development compact ensemble trained through 2016, with validation-selected stopping. It uses non-invest 2017–2018 data to select the largest half-knot review threshold meeting an illustrative 80 percent empirical recall target. The selected threshold is 7.5 knots. The RI definition remains observed change at least 30 knots. On 876 non-invest 2019–2020 cases, 52 have RI. A 30-knot trigger identifies 9 and flags 12; 7.5 identifies 42 and flags 242. Lowering the trigger adds 230 reviews for 33 more detections. The extension was designed after primary test inspection. The validation period also serves early stopping, and the 63.0–93.1 percent recall interval is wide. It is not an agency-approved policy or a probability. Sources: PRACTICAL_USE.md and results/practical/.');
  table(s,[['Same screening model, 876 cases','30 kt trigger','7.5 kt trigger'],['RI cases identified (of 52)','9','42'],['RI cases missed','43','10'],['Cases sent for review','12','242'],['Reviews without RI','3','200']],[650,250,252],170,350,28);
  txt(s,'33 more detections require 230 additional reviews.',64,554,1150,60,34,C.teal,true);
  txt(s,'Separate development model. Exploratory results require new-season validation.',64,626,1150,35,23,C.muted);break;
 case 13:
  s=base(p,'Backup: demo outcomes and research limits',n,'These rows are a presentation fallback if the local browser fails. Each outcome equals archived initial wind plus the archived 24-hour change. The dates are UTC. Examples were chosen after evaluation and are illustrative. The main sample contains invest IDs which can be reused and renamed. The paper uses a smaller matched cohort, and released inputs had already been filled. We have not established probability calibration, operational superiority, current-season performance or landfall skill. Sources: results/test_predictions.csv and site/public/assets/cases.json.');
  table(s,[['Example (UTC)','Initial','Forecast +24 h','Outcome +24 h'],['Marco, Aug 22 2020, 12:00','55 kt','64.7 kt','60 kt'],['Delta, Oct 5 2020, 12:00','35 kt','50.8 kt','95 kt'],['Marco, Aug 24 2020, 06:00','55 kt','26.4 kt','25 kt']],[500,160,260,232],176,305,26);
  txt(s,'Limits: two test seasons, upstream-filled data, approximate storm-ID groups.',64,529,1150,76,30);
  txt(s,'No calibrated landfall probability or emergency-action threshold is produced.',64,618,1150,42,25,C.muted);break;
 case 14:
  s=base(p,'References and reproducibility',n,'Primary paper and source data are cited here. All original code notices are preserved under references. The repository contains exact dependencies, source hashes, experiment settings, run logs, predictions and tests. Individual course project by Kimberly Huang. OpenAI Codex assisted with implementation, execution and documentation. This deck distinguishes my extensions from the published work.');
  txt(s,'Xu et al. (2021)\nDeep Learning Experiments for Tropical Cyclone Intensity Forecasts\nWeather and Forecasting 36, 1453–1470\ndoi:10.1175/WAF-D-20-0104.1',64,170,1150,190,29);
  txt(s,'Data: doi:10.5281/zenodo.4784610 (CC BY 4.0)\nAuthor code: DOE-ICoM/tropicalcyclone_MLP (BSD-2-Clause)\nTools: PyTorch, scikit-learn, NumPy, pandas and Jupyter',64,392,1150,155,27);
  txt(s,REPO.replace('https://',''),64,580,1150,78,27,C.teal,true);break;
 default:throw Error('Unknown slide '+n);
 }
 if(n>10)s.hidden=true;
 }
 return {slides:p.slides.items.length};
}
