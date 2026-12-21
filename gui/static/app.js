import {traces, spectrum, scalp, trend} from './plots.js'

const $ = id => document.getElementById(id)
const replay = document.documentElement.hasAttribute('data-replay')
const names = {shallow:'ShallowFBCSPNet',eegnet:'EEGNet',fbcsp_svm:'FBCSP + SVM'}
const hand = ['左手','右手']
const pad = n => String(n).padStart(2,'0')
const time = s => pad(Math.floor(s/60))+':'+pad(Math.floor(s%60))
const options = (el,entries) => el.replaceChildren(...entries.map(([key,text])=>new Option(text,key)))
let meta, indices, pos, signal, past, rows, result, elapsed, hold, phase, playing, last
let generation=0, animation, plotKey
const duration = () => meta.samples/meta.fs
const selected = () => $('model').value==='all' ? Object.keys(names) : [$('model').value]

// 仅在线模式使用二进制接口。每次只提前读取下一段波形。
let startup, pending, controller
async function readPacket(url){
  const res=await fetch('/api/'+url,{signal:controller?.signal})
  if(!res.ok) throw Error('脑电数据加载失败 HTTP '+res.status)
  const buffer=await res.arrayBuffer()
  const view=new DataView(buffer)
  const offset=4+view.getUint32(0,true)
  const header=JSON.parse(new TextDecoder().decode(new Uint8Array(buffer,4,offset-4)))
  const samples=(buffer.byteLength-offset)/(2*header.scale.length)
  const wave=header.scale.map((scale,k)=>{
    const row=new Float32Array(samples)
    for(let i=0;i<samples;i++) row[i]=view.getInt16(offset+2*(k*samples+i),true)*scale
    return row
  })
  return {...header,wave}
}
function prefetch(){
  if(replay || pending || pos+1>=indices.length) return
  const path='wave/'+$('subject').value+'/'+indices[pos+1]
  // 预取失败时，在真正切换试次时重试。
  pending={path,request:readPacket(path).catch(()=>null)}
}
async function get(path){
  if(!replay && path==='subjects'){
    startup=await readPacket('start')
    return startup.subjects
  }
  if(!replay && path.startsWith('session/')){
    const subject=path.split('/')[1]
    if(!startup || startup.subjects[0]!==subject){
      const id=generation
      const first=await readPacket('start?subject='+encodeURIComponent(subject))
      if(id!==generation) return
      startup=first
    }
    const first=startup
    startup=null
    pending={path:'wave/'+subject+'/0',request:Promise.resolve(first)}
    return first.session
  }
  if(!replay && path.startsWith('signal/')){
    const url=path.replace('signal/','wave/')
    const next=pending
    pending=null
    if(next?.path===url){
      const id=generation
      const packet=await next.request
      if(packet || id!==generation) return packet
    }
    return readPacket(url)
  }
  if(replay){
    const [route,query]=path.split('?')
    const [kind,subject,index]=route.split('/')
    if(kind==='predict'){
      const model=new URLSearchParams(query).get('model')
      const {truth,results}=meta.predictions[index]
      return {truth,results:results.filter(r=>model==='all'||r.name===model)}
    }
    const file=kind==='subjects'?'subjects':subject+'/'+(kind==='session'?'session':index)
    const response=await fetch('./data/'+file+'.json')
    if(!response.ok) throw Error('无法读取回放数据 '+file)
    return response.json()
  }
  const res = await fetch('/api/'+path,{cache:'no-store',signal:controller?.signal})
  if(!res.ok) throw Error((await res.json().catch(()=>null))?.detail || '请求失败，请查看 Uvicorn 终端')
  return res.json()
}
function status(){
  $('state').textContent = !playing && ['回放中','结果展示'].includes(phase) ? '已暂停' :
    replay && phase==='推理中' ? '读取结果' : phase
  $('play').disabled = ['加载中','推理中','加载失败'].includes(phase)
  $('play').textContent = playing ? 'Ⅱ　暂停' : phase==='已结束' ? '↻　重新回放' :
    phase==='就绪' ? '▶　开始回放' : '▶　继续'
  for(const id of ['subject','run','random','model']) $(id).disabled = !['就绪','已结束','加载失败'].includes(phase)
}
function fail(e,id){
  if(id!==generation) return
  playing=false
  phase='加载失败'
  $('error').hidden=false
  $('error').textContent=e.message+'。请检查数据和权重后重置。'
  status()
}
function draw(){
  if(!signal) return
  const preview=phase==='就绪'
  const count=preview ? meta.samples : Math.min(meta.samples,Math.floor(elapsed*meta.fs))
  const channels=[...$('channels').querySelectorAll(':checked')].map(el=>+el.value)
  $('wave').style.minHeight=channels.length*29+24+'px'
  traces(meta,channels,past,signal,count,+$('span').value,+$('gain').value)
  const frame=signal.frames.filter(f=>f.end<=count).at(-1)
  if(plotKey!==frame){
    plotKey=frame
    spectrum(frame,+$('band').value)
    scalp(meta,frame,+$('band').value)
  }
  $('clock').textContent=time(pos*duration()+elapsed)
  $('progress').value=elapsed/duration()
  $('window').textContent=preview ? '首个试次预览' : elapsed.toFixed(2)+' / '+duration()+' s'
  $('trial').textContent='R'+pad(meta.runs[indices[pos]])+'　'+pad(pos+1)+' / '+indices.length
}
function redraw(){plotKey=null;draw()}
function prediction(){
  const chosen=result?.results.find(r=>r.name===$('focus').value)
  $('left').classList.toggle('active',chosen?.label===0)
  $('right').classList.toggle('active',chosen?.label===1)
  $('decision').textContent=chosen ? hand[chosen.label]+'运动想象' :
    phase==='推理中' ? (replay?'读取结果':'模型推理中') : phase==='回放中' ? '收集信号中' : '等待回放'
  $('truth').textContent=!$('reveal').checked ? '真实标签已隐藏' : chosen ?
    '真实 '+hand[result.truth]+' · '+(chosen.label===result.truth?'正确':'错误') : '真实标签　—'
  $('scores').innerHTML=selected().map(name=>{
    const r=result?.results.find(item=>item.name===name)
    let value='—'
    if(r){
      const score=name==='fbcsp_svm' ? '决策值 '+r.score.toFixed(3) :
        'Softmax '+((r.label?r.score:1-r.score)*100).toFixed(1)+'%'
      value=hand[r.label]+' '+score+(replay?'':' '+r.ms+' ms')
    }
    return '<div><span>'+names[name]+'</span><span>'+value+'</span></div>'
  }).join('')
}
function stats(){
  const focus=$('focus').value, show=$('reveal').checked
  const list=rows.filter(row=>row.name===focus)
  const n=list.length, hits=list.filter(row=>row.truth===row.label).length
  $('recordModel').textContent=names[focus]
  $('focus').title='选择手势高亮、准确率和记录对应的模型'
  $('accuracy').textContent=show && n ? (100*hits/n).toFixed(1)+'%' : '—'
  $('counts').textContent='共 '+n+' 次'+(show?'　正确 '+hits+'　错误 '+(n-hits):'')
  $('csv').disabled=!n || !show
  $('csv').title=show?'导出本次所有模型的记录':'显示答案后可导出'
  trend(show?list:[])
  $('history').innerHTML=list.reverse().map(r=>'<tr>'+[
    r.time,'R'+pad(r.run),pad(r.index+1),hand[r.label],show?hand[r.truth]:'—',
    show?(r.label===r.truth?'正确':'错误'):'—',replay?'回放':r.ms+' ms'
  ].map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('') ||
    '<tr><td colspan="7">完成首个试次后，预测结果会显示在这里。</td></tr>'
  const matrix=[[0,0],[0,0]]
  for(const r of list) matrix[r.truth][r.label]++
  $('matrix').innerHTML=show ? '<table><tr><th>混淆矩阵</th><th>预测左手</th><th>预测右手</th></tr>'+
    matrix.map((row,i)=>'<tr><th>真实'+hand[i]+'</th>'+row.map((v,j)=>
      '<td class="'+(i===j?'hit':'')+'">'+v+'</td>').join('')+'</tr>').join('')+'</table>' : '答案已隐藏'
}
function refresh(){prediction();stats()}

async function loadSignal(id){
  phase='加载中'
  status()
  const next=await get('signal/'+$('subject').value+'/'+indices[pos])
  if(id!==generation) return
  if(signal) past=[signal,...past.slice(0,2)]
  signal=next
  elapsed=0
  result=null
  phase=playing?'回放中':'就绪'
  status()
  redraw()
  prediction()
  if(playing) resume()
}
async function reset(reload=false){
  const id=++generation
  controller?.abort()
  controller=new AbortController()
  pending=null
  cancelAnimationFrame(animation)
  playing=false
  phase='加载中'
  $('error').hidden=true
  pos=elapsed=0
  result=signal=null
  rows=[]
  past=[]
  options($('focus'),selected().map(k=>[k,names[k]]))
  status()
  refresh()
  try{
    if(reload || !meta){
      const info=await get('session/'+$('subject').value)
      if(id!==generation) return
      meta=info
      options($('run'),[['0','全部轮次'],...[...new Set(meta.runs)].map(r=>[r,'R'+pad(r)])])
      $('channels').replaceChildren()
      meta.names.forEach((name,k)=>{
        const label=document.createElement('label'), box=document.createElement('input')
        box.type='checkbox'
        box.value=k
        box.checked=['FC3','FC4','C3','CZ','C4','CP3','CP4'].includes(name)
        label.append(box,name)
        $('channels').append(label)
      })
      $('info').textContent=meta.fs+' Hz · 4–40 Hz · 粉色标记当前试次'
      $('fold').textContent='外层测试折 '+meta.fold.toUpperCase()+'　/　SEED 113'
    }
    indices=meta.runs.map((_,i)=>i).filter(i=>!+$('run').value || meta.runs[i]===+$('run').value)
    await loadSignal(id)
  }catch(e){fail(e,id)}
}
async function infer(){
  const id=generation
  phase='推理中'
  status()
  prediction()
  try{
    const index=indices[pos]
    const reply=await get('predict/'+$('subject').value+'/'+index+'?model='+$('model').value)
    if(id!==generation) return
    result=reply
    for(const item of result.results){
      rows.push({...item,index,run:meta.runs[index],truth:result.truth,time:$('clock').textContent})
    }
    phase='结果展示'
    hold=1.5
    refresh()
    status()
    resume()
  }catch(e){fail(e,id)}
}
function resume(){
  prefetch()
  last=performance.now()
  animation=requestAnimationFrame(tick)
}
function tick(now){
  const delta=Math.max(0,now-last)/1000
  last=now
  if(phase==='回放中'){
    elapsed=Math.min(duration(),elapsed+delta*+$('speed').value)
    draw()
    if(elapsed>=duration()) return infer()
  }else if(phase==='结果展示'){
    hold-=delta
    if(hold<=0){
      if(pos+1===indices.length){
        playing=false
        phase='已结束'
        status()
        return
      }
      pos++
      const id=generation
      return loadSignal(id).catch(e=>fail(e,id))
    }
  }
  animation=requestAnimationFrame(tick)
}
$('play').onclick=async()=>{
  if(phase==='已结束') await reset()
  if(phase==='加载失败' || phase==='加载中') return
  playing=!playing
  if(phase==='就绪'){
    phase='回放中'
    redraw()
    prediction()
  }
  status()
  if(playing) resume()
  else cancelAnimationFrame(animation)
}
$('reset').onclick=()=>reset(phase==='加载失败')
$('subject').onchange=()=>reset(true)
$('random').onclick=()=>{
  const el=$('subject')
  el.selectedIndex=(el.selectedIndex+1+Math.floor(Math.random()*(el.length-1)))%el.length
  reset(true)
}
$('model').onchange=$('run').onchange=()=>reset()
$('focus').onchange=$('reveal').onchange=refresh
$('gain').onchange=$('span').onchange=$('band').onchange=redraw
$('channels').onchange=e=>{
  if(!$('channels').querySelector(':checked')) e.target.checked=true
  redraw()
}
window.onresize=()=>{if(signal){redraw();stats()}}
$('csv').onclick=()=>{
  const header='subject,fold,seed,run,subject_trial,signal_time,model,truth,prediction,right_score,score_type,ms'
  const lines=rows.map(r=>[$('subject').value,meta.fold,113,r.run,r.index+1,r.time,r.name,
    hand[r.truth],hand[r.label],r.score,r.name==='fbcsp_svm'?'decision':'softmax',r.ms].join(','))
  const link=document.createElement('a')
  link.href=URL.createObjectURL(new Blob(['\uFEFF'+[header,...lines].join('\r\n')],{type:'text/csv;charset=utf-8'}))
  link.download='EEG-'+$('subject').value+'-R'+$('run').value+'.csv'
  link.click()
  setTimeout(()=>URL.revokeObjectURL(link.href),1000)
}
async function init(){
  phase='加载中'
  status()
  const subjects=await get('subjects')
  if(!subjects.length) throw Error('没有匹配到预处理数据')
  options($('subject'),subjects.map(s=>[s,s]))
  await reset(true)
}
init().catch(e=>fail(e,generation))
