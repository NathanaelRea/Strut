// Browser API. See README.md for the wire protocol and cursor semantics.
/**
 * @typedef {{engine:{name:string,version:string,binary?:string},roots:string[],engines?:Record<string,{name:string,version:string,binary:string|null,available:boolean}>,pythonInterpreter?:string|null,threads?:{default:number,max:number},savedRunsDirectory?:string,retention?:{budgetBytes:number,sessionOnly:boolean,savedRunsDirectory?:string}}} Meta
 * @typedef {{path:string,name:string,group:string,language?:"tcl"|"python",role?:"entry"|"included"|"fragment",includes?:string[],includedBy?:string[],roots?:string[]}} Script
 * @typedef {{path:string,text:string,mtime?:number}} Source
 * @typedef {{id:number,type:string,nodes:number[],section?:string|null,material?:string|null}} Element
 * @typedef {{ndm:1|2|3,nodeIds:number[],coords:number[],elements:Element[],fixed:{node:number,dofs:number[]}[],masses?:{nodes:number[],values:number[]},constraints?:{type:string,retained:number,constrained:number[]}[]}} Geometry
 * @typedef {{ndf:number,elementTypes:Record<string,number>,materials:number,sections:number,transforms:number,totalMass:number[],bbox:number[]}} ModelSummary
 * @typedef {{geometry:Geometry,modelId?:string,summary?:ModelSummary}} Model
 * @typedef {{tag:number,ndf:number,coords:number[],fixed:number[],mass:number[],loads:{pattern:number,values:number[]}[]}} NodeDetail
 * @typedef {Element & {length?:number,props:Record<string,unknown>}} ElementDetail
 * @typedef {{y:number,z:number,area:number,material:string|number}} Fiber
 * @typedef {{tag:string,type:string,kind?:string,fiberCount?:number,fibers?:Fiber[]} & Record<string,unknown>} Property
 * @typedef {{materials:Property[],sections:Property[],transforms:Property[]}} Properties
 * @typedef {{level:"info"|"warn"|"error",code:string,message:string,nodes?:number[],elements?:number[]}} Check
 * Mode indices are 1-based, including shape requests.
 * @typedef {{index:number,eigenvalue:number,period:number,frequency:number,participationMassRatios?:Record<string,number>,cumulativeParticipationMassRatios?:Record<string,number>,participationSuspect?:boolean}} Mode
 * @typedef {"running"|"completed"|"failed"|"cancelled"} RunStatus
 * @typedef {RunStatus|"idle"|"starting"|"completed-with-failures"} RunOutcome
 * @typedef {{runId:string,path:string,status:RunStatus,outcome?:RunOutcome,mtime?:number|null,scriptMtime?:number|null,startedAt:number,wallMs?:number,frames:number,threads?:number,calls?:number,error?:string,pinned?:boolean,saved?:boolean,bytes?:number,engine?:{name:string,version:string}}} RunInfo
 * @typedef {{budgetBytes:number,usedBytes:number,savedBytes?:number,refusal?:string|null,wouldEvict:RunInfo|null,lastEvicted?:{run:RunInfo,at:number,byRunId:string}|null}} Retention
 * @typedef {{seq:number,ms:number} & (
 *   {kind:"log",stream:"stdout"|"stderr",text:string} |
 *   {kind:"error",message:string,file?:string,line?:number,trace:string,frames?:{file:string,line:number,name:string}[]} |
 *   {kind:"model",nodes:number,elements:number,firstFrame:number} |
 *   {kind:"analyze-start",call:number,command:string,steps?:number} |
 *   {kind:"progress",call:number,step:number,steps?:number,time:number,frames:number,stepsPerSec:number} |
 *   {kind:"analyze",call:number,command:string,rc:number,time:number,frames:number,patternFactors?:Record<string,number>} |
 *   {kind:"capture-stopped",field:string,reason:string,historyOnly:boolean} |
 *   {kind:"status",status:RunStatus,exitCode?:number,wallMs?:number}
 * )} RunEvent
 * @typedef {{status:RunStatus,events:RunEvent[],next:number}} Events
 * @typedef {{firstFrame:number,count:number,next:number,times:number[],peaks:number[]}} FramesMeta
 * @typedef {Float32Array & {from:number,count:number,width:number}} FrameData
 * @typedef {Float32Array & {count:number}} Envelope
 * @typedef {{times:number[],ux:number[],uy:number[],uz:number[]}} NodeHistory
 * @typedef {{nodes:number[],times:number[],fx:number[],fy:number[],fz:number[]}} Reactions
 * @typedef {{name:string,bytes:number,cols:number,rows?:number}} Output
 * Optional OutputRead.calls contains the 1-based analyze call for each returned row.
 * @typedef {{name:string,cols:number[],rows:number[][],totalRows:number,stride:number,calls?:number[],frameStart?:number,frameStop?:number}} OutputRead
 * @typedef {Error & {unsupported?:boolean,status?:number,log?:string,file?:string,line?:number,trace?:string,needsDecision?:"would-evict"|"cannot-save",run?:RunInfo}} ApiError
 * @typedef {{onEvents:(status:RunStatus,events:RunEvent[])=>void,onMeta:(meta:FramesMeta)=>void,onError:(error:ApiError)=>void,onEnd:()=>void}} RunWatcher
 *
 * @typedef {[number,number]} TagRange Inclusive tag range.
 * @typedef {{history?:boolean,envelope?:boolean,interval?:number,groups?:string[],elements?:TagRange[]}} CaptureOption
 * @typedef {{preset?:"quick"|"standard"|"full"|"none",quantities?:Record<string,false|CaptureOption>}} Capture
 * @typedef {{id:string,label:string,available:boolean,availableEntities:number,availabilityReason:string|null,entities:number,values:number,recorderValuesPerStep:number,option:CaptureOption|null,bytesPerStep:number,per100StepsBytes?:number,envelopeBytes:number,totalBytes:number|null,refusal?:string,suggestedScope?:CaptureOption,solverOverheadNsPerValue?:number|null,solverOverheadRangeMs?:number[]|null}} PlanQuantity
 * @typedef {{source:"history"|"cost-model"|"unknown",rangeMs:number[]|null,label?:string|null,per100StepsRangeMs?:number[]|null,includesCapture:boolean,baselineRangeMs:number[]|null,extraSource:"history"|"calibration"|"none"|"unknown",extraRangeMs:number[]|null,knownRecorderRangeMs:number[]|null,unknownRecorderQuantities:string[]}} PlanTime
 * @typedef {{preset:"quick"|"standard",reason:string}} CaptureRecommendation
 * @typedef {{capture:Capture,recommended:CaptureRecommendation,threads:number|null,quantities:PlanQuantity[],stepCount:number|null,stepSource:string,legacyFrameBytes:number|null,totalBytes:number|null,per100StepsBytes?:number,wouldEvict?:RunInfo|null,retention?:Retention,freeBytes:number,reserveBytes:number,fits:boolean|null,refusal?:string,time:PlanTime}} Plan
 * @typedef {{id:string,name:string|null,parent?:string|null,kind?:string,elements:TagRange[],nodes:TagRange[]}} Group
 * @typedef {{id:string,name:string,z:number,nodes:TagRange[]}} Level
 * @typedef {{title?:string,units?:Record<string,string>,groups:Group[],levels:Level[],levelSource:string,verticalAxis:number,patterns:object[],timeSeries:object[],inputMotion?:object}} ModelMetadata
 * @typedef {{frames:number,total:number,interval:number}} Coverage
 * @typedef {{name:string,response:string,elements:number[],columns:{from:number|null,to:number|null,time:number|null}}} NativeRecorder
 * @typedef {{member:number,station:number,value:number,frame:number}} DiagramPeak
 * @typedef {{id:string,quantity:string,width:number,entityCount:number,option:Required<CaptureOption>,count:number,lastFrame?:number|null,samples:number,historyStopped:string|null,error:string|null,historyBytes:number,envelopeBytes:number,parseMs:number,storeMs:number,coverage?:Coverage,envelopeCoverage?:Coverage}} Field
 * Fibre entities use the two repeating component names stress/strain over Entity.fibers.
 * @typedef {{id:number,offset:number,width:number,components:string[],point?:number,fibers?:number[][],nodes?:number[]}} Entity
 * @typedef {{from:number,count:number,width:number,steps:Uint32Array,times:Float64Array,coverage?:Coverage|null}} FieldIndex
 * @typedef {{count:number,width:number,min:Float32Array,max:Float32Array,minFrames:Uint32Array,maxFrames:Uint32Array,coverage?:Coverage|null}} FieldEnvelope
 * @typedef {{tag:number,xField:string,yField:string,xComponent:number,yComponent:number,xLabel:string,yLabel:string,fiber?:number[]}} Pair
 * @typedef {{source:string,interior?:"recorded"|"equilibrium"|"interpolated",memberLoads?:boolean|null,discontinuities?:number[],components:string[],stations:number[],coverage?:Coverage,recordedComponents:string[][],axes:number[][]|null,frame?:number,values?:number[][],min?:number[][],max?:number[][],minFrames?:number[][],maxFrames?:number[][]}} Diagram
 * @typedef {{status:"captured"|"not-captured"|"unsupported-type"|"over-budget"|"partial"|"frame-missing"|"suspended"|"thinned",reason:string,coverage?:Coverage,nativeRecorders?:NativeRecorder[],suspendedBy?:"mode",fix:{quantities:string[],scope:CaptureOption}|null}} FieldAvailability
 * @typedef {{mode:"centroid"|"origin"|"point",point:number[]}} Reference
 * @typedef {{elements?:number[],nodes?:number[],axis?:number,coordinate?:number,group?:string,tolerance?:number,reference?:Reference,about?:number[],from?:number,count?:number}} Cut
 *
 * @typedef {Object} Api
 * @property {(path:string)=>Promise<{path:string,files:{path:string,parent:string|null,line:number|null}[]}>} scriptTree
 * @property {(path:string)=>Promise<{capture:Capture|null}>} lastCapture
 * @property {(path:string,threads?:number,capture?:Capture,steps?:number)=>Promise<Plan>} planRun
 * @property {(id:string)=>Promise<ModelMetadata>} modelMetadata
 * @property {(id:string)=>Promise<ModelMetadata>} runMetadata
 * @property {(id:string)=>Promise<{firstFrame:number,status:RunStatus,outcome?:RunOutcome,scriptMtime?:number,fields:Field[],capturePlan?:Plan,supported?:Record<string,TagRange[]>}>} fields
 * @property {(id:string,field:string,from?:number,count?:number)=>Promise<{id:string,from:number,next:number,total:number,entities:Entity[]}>} fieldLayout
 * @property {(id:string,field:string,from?:number,count?:number)=>Promise<FrameData>} fieldData
 * @property {(id:string,field:string,from?:number,count?:number)=>Promise<FieldIndex>} fieldIndex
 * @property {(id:string,field:string,tag:number,from?:number,count?:number)=>Promise<FrameData>} fieldEntity
 * @property {(id:string,field:string)=>Promise<FieldEnvelope>} fieldEnvelope
 * @property {(id:string,frame:number,envelope:boolean)=>Promise<Record<string,Diagram|string>>} [memberInteriors]
 * @property {(id:string,tag:number,frame?:number,envelope?:boolean)=>Promise<Diagram>} memberDiagram
 * @property {(id:string,tag:number)=>Promise<{pairs:Pair[]}>} responsePairs
 * @property {(id:string,tag:number,index:number,from?:number,count?:number)=>Promise<Pair & {frames:number[],times:number[],x:number[],y:number[],next:number}>} pairHistory
 * @property {(id:string,tag:number)=>Promise<{node:number,firstFrame:number,min:number[],max:number[],minFrame:number[],maxFrame:number[],peakAbs?:number[],peakAbsFrame?:number[],peakMagnitude:number,peakMagnitudeFrame:number}>} nodeExtremes
 * @property {(id:string,definition:Cut)=>Promise<{about:number[],reference?:Reference,terms:number,coverage?:Coverage,dependencies?:string[],rows:{frame:number,time:number,force:number[],moment:number[]}[],next:number}>} sectionCut
 * @property {(id:string,frame:number,group?:string,reference?:Reference)=>Promise<{frame:number,about:number[],reference?:Reference,rows:{level:string,z:number,force?:number[],moment?:number[],terms?:number,error?:string}[]}>} storeyProfile
 * @property {(id:string,group?:string,reference?:Reference)=>Promise<{ready:boolean,done:number,total:number,rows:object[],reference?:Reference,availability?:Record<string,FieldAvailability>,error?:string}>} storeyEnvelope
 * @property {()=>Promise<Meta>} meta
 * @property {()=>Promise<Script[]>} listScripts
 * @property {(path:string)=>Promise<Script>} openScript
 * @property {(path:string)=>Promise<Source>} readSource
 * @property {(path:string,text:string)=>Promise<{path:string,mtime:number}>} saveSource
 * @property {(path:string)=>Promise<Model>} inspect
 * @property {(modelId:string,tag:number)=>Promise<NodeDetail>} nodeDetail
 * @property {(modelId:string,id:number)=>Promise<ElementDetail>} elementDetail
 * @property {(modelId:string)=>Promise<Properties>} properties
 * @property {(modelId:string,tag:string|number)=>Promise<Property>} section
 * @property {(modelId:string)=>Promise<Check[]>} checks
 * @property {(path:string,count:number)=>Promise<{modelId:string,modes:Mode[]}>} modes
 * @property {(modelId:string,index:number)=>Promise<Float32Array>} modeShape
 * @property {(path:string,threads?:number,capture?:Capture,steps?:number,confirmEvict?:string)=>Promise<string>} startRun
 * @property {()=>Promise<RunInfo[]>} listRuns
 * @property {(expectedBytes?:number)=>Promise<{runs:RunInfo[],retention:Retention}>} runHistory
 * @property {(id:string)=>Promise<Source & {sidecar:object}>} [runSource]
 * @property {(id:string,pinned:boolean)=>Promise<RunInfo>} pinRun
 * @property {(id:string)=>Promise<object>} deleteRun
 * @property {(id:string,since?:number,signal?:AbortSignal)=>Promise<Events>} events
 * @property {(id:string)=>Promise<Model>} runGeometry
 * @property {(id:string,since?:number,signal?:AbortSignal)=>Promise<FramesMeta>} framesMeta
 * @property {(id:string,from:number,count:number)=>Promise<FrameData>} framesData
 * @property {(id:string,tag:number)=>Promise<NodeHistory>} nodeHistory
 * @property {(id:string)=>Promise<Envelope>} envelope
 * @property {(id:string)=>Promise<Reactions>} reactions
 * @property {(id:string)=>Promise<Output[]>} listOutputs
 * @property {(id:string,name:string,options?:{cols?:number[],maxRows?:number})=>Promise<OutputRead>} readOutput
 * @property {(id:string)=>Promise<void>} cancelRun
 * @property {(id:string,watcher:RunWatcher)=>()=>void} watchRun
 */
export const TERMINAL = ["completed", "failed", "cancelled"];
