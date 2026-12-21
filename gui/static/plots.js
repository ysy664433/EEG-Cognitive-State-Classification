const ink = '#C6D0F5', pink = '#F2D5CF', grid = ink+'29'
function surface(id) {
  const el = document.getElementById(id)
  const w = el.clientWidth, h = el.clientHeight, d = devicePixelRatio
  el.width = w*d
  el.height = h*d
  const c = el.getContext('2d')
  c.scale(d,d)
  c.font = '12px Consolas, monospace'
  c.fillStyle = ink
  c.textBaseline = 'middle'
  function line(points,color=grid,width=1) {
    c.beginPath()
    for (const [x,y] of points) c.lineTo(x,y)
    c.strokeStyle = color
    c.lineWidth = width
    c.stroke()
  }
  return {c,w,h,line}
}

export function traces(meta,channels,previous,current,count,seconds,gain) {
  const {c,w,h,line} = surface('wave')
  const total = meta.fs*seconds, dx = (w-48)/total
  const x = i => w-7+(i-count)*dx
  const step = (h-22)/channels.length
  c.fillStyle = pink+'0B'
  c.fillRect(x(0),0,count*dx,h-22)
  c.fillStyle = ink
  for(let s=0;s<=seconds;s++) {
    const px = w-7-s*meta.fs*dx
    line([[px,0],[px,h-22]])
    c.fillText(s ? '-'+s+'s' : '0',px-(s?10:5),h-8)
  }
  channels.forEach((k,row)=>{
    const y = (row+.5)*step
    line([[41,y],[w-7,y]])
    const color = ['C3','C4'].includes(meta.names[k]) ? pink : ink
    c.fillStyle = color
    c.fillText(meta.names[k],0,y)
    let end = count
    for(const part of [current,...previous]) {
      const start = end-(part===current ? count : meta.samples)
      const points = []
      for(let i=Math.max(start,count-total);i<end;i++){
        const v = Math.max(-1,Math.min(1,part.wave[k][i-start]/gain))
        points.push([x(i),y-v*step*.48])
      }
      line(points,color,1.15)
      end = start
      if(end<=count-total) break
    }
  })
  line([[x(0),0],[x(0),h-22]],pink+'99')
}

export function spectrum(frame,band) {
  const {c,w,h,line} = surface('psd')
  const x = hz => 31+(hz-4)*(w-48)/36
  for(const hz of [4,8,13,20,30,40]){
    line([[x(hz),12],[x(hz),h-24]])
    c.fillText(hz,x(hz)-6,h-10)
  }
  if(!frame) return
  const [lo,hi] = [[8,13],[13,30],[4,40]][band]
  c.fillStyle = pink+'1C'
  c.fillRect(x(lo),12,x(hi)-x(lo),h-36)
  const a = frame.spectrum
  const low = Math.floor(Math.min(...a)/5)*5
  const high = Math.ceil(Math.max(...a)/5)*5+1
  const y = v => h-24-(v-low)*(h-36)/(high-low)
  c.fillStyle = ink
  for(let t=low;t<=high;t+=10){
    line([[30,y(t)],[w-17,y(t)]])
    c.fillText(t,1,y(t))
  }
  line(a.map((v,i)=>[x(i+4),y(v)]),pink,2)
  c.fillText('Hz',w-14,h-10)
}

// 逆距离加权插值，色阶随当前帧的电极功率范围调整。
export function scalp(meta,frame,band) {
  const {c,w,h,line} = surface('map')
  const r = Math.min(w,h)/2-13
  c.translate(w/2,h/2+2)
  const a = frame?.bands[band]
  const key = document.getElementById('scale')
  key.textContent = '等待 1 秒信号'
  if(a) {
    const min = Math.min(...a), max = Math.max(...a)
    key.textContent = '蓝 '+min.toFixed(1)+' — '+max.toFixed(1)+' 粉 · dB re 1 μV²'
    const tile = document.createElement('canvas')
    tile.width = tile.height = 84
    const ctx = tile.getContext('2d')
    for(let i=0;i<84;i++) for(let j=0;j<84;j++){
      const x=(i-41.5)/42, y=(41.5-j)/42
      if(x*x+y*y>1) continue
      let power=0, weight=0
      meta.points.forEach(([u,v],k)=>{
        const q=1/((x-u)**2+(y-v)**2+.001)**1.5
        power+=a[k]*q
        weight+=q
      })
      const t=(power/weight-min)/(max-min||1)
      ctx.fillStyle='rgb('+(75+167*t)+','+(98+115*t)+','+(154+53*t)+')'
      ctx.fillRect(i,j,1,1)
    }
    c.drawImage(tile,-r,-r,2*r,2*r)
  }
  line([[-7,-r],[0,-r-9],[7,-r]],ink)
  c.beginPath()
  c.arc(0,0,r,0,2*Math.PI)
  c.stroke()
  meta.points.forEach(([x,y],k)=>{
    const name = meta.names[k]
    c.fillStyle = a ? '#303446' : ink
    c.beginPath()
    c.arc(x*r,-y*r,1.4,0,Math.PI*2)
    c.fill()
    if(['C3','C4'].includes(name)) c.fillText(name,x*r-6,-y*r-8)
  })
}

export function trend(rows) {
  const {c,w,h,line} = surface('trend')
  line([[0,h/2],[w,h/2]])
  let hits=0
  const points=rows.map((row,i)=>{
    hits+=Number(row.label===row.truth)
    return [2+i*(w-4)/Math.max(rows.length-1,1),h-3-hits/(i+1)*(h-6)]
  })
  line(points,pink,2)
  if(points.length) c.fillRect(...points.at(-1),3,3)
}
