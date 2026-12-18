// The ribbon is decorative. Its three links follow the inference stages.
(() => {
 const canvas=document.querySelector('#flow'), button=document.querySelector('#motion')
 const ctx=canvas.getContext('2d'), base=document.createElement('canvas')
 const motion=matchMedia('(prefers-reduced-motion: reduce)')
 const {sin,cos,PI}=Math
 let w,h,phase=0,last=0,frame,visible=false,paused=motion.matches
 function point(u,v,layer=0){
   const envelope=sin(Math.min(1,Math.max(0,u))*PI)**.6
   const a=(u-.23)*PI*3.06
   const y=.552-.219*sin(a-.94)+.07*cos(2*a+1)
   const twist=2*PI*(u-.5)*1.28+v*1.92+layer*2.5
   const r=(.115+.102*envelope)*(.82+.22*cos(PI*4*u))
   return [w*(u+.09*cos(twist)*envelope-.045*v),h*(y+r*sin(twist)+.077*v+.035*layer)]
 }
 function drawBase(){
   w=canvas.clientWidth; h=canvas.clientHeight
   const scale=Math.min(devicePixelRatio||1,2)
   base.width=canvas.width=w*scale;base.height=canvas.height=h*scale
   const c=base.getContext('2d')
   c.scale(scale,scale); ctx.setTransform(scale,0,0,scale,0,0)
   let seed=123
   function random(){seed=seed*16807%2147483647;return seed/2147483647}
   for(let x=6;x<w;x+=26)for(let y=10;y<h;y+=26){
     c.fillStyle='rgba(120,189,241,.16)';c.fillRect(x,y,1.1,1.1)
   }
   c.globalCompositeOperation='lighter'
   for (const layer of [1,0]){
     const grad=c.createLinearGradient(0,0,w,0)
     const colors=layer?['#0e2260','#3c48bb','#7d71ec','#1163ae','#4866ee']:['#2157a3','#317efd','#4fd4ff','#6cffe2','#00b697']
     colors.forEach((color,i)=>grad.addColorStop(i/4,color))
     c.strokeStyle=grad
     for(let j=0;j<=108;j++){
       let v=j/54-1
       c.beginPath()
       for(let i=-20;i<=270;i++){
         let [x,y]=point(i/250,v,layer)
         c.lineTo(x,y)
       }
       c.lineWidth=j%13===0?1.15:.65
       c.globalAlpha=(layer?.21:.56)*(.6+.4*cos(v*7))
       if(!layer && j%12===0)c.globalAlpha=.82
       c.stroke()
     }
     for(let i=0;i<12600;i++){
       const u=random()*1.09,v=random()*2-1
       const [x,y]=point(u,v,layer)
       const spread=random()**4*h*.18
       c.globalAlpha=random()*(layer?.57:.93)
       c.fillStyle=layer?'#5987fb':u<.5?'#75baff':'#6ffdd7'
       const radius=random()**3*1.6+.32
       c.fillRect(x+(random()-.5)*spread,y+(random()-.5)*spread*2,radius,radius)
     }
   }
   c.globalAlpha=1
   c.strokeStyle='#90fff788';c.setLineDash([3,5]);c.lineWidth=1
   c.beginPath();c.moveTo(w*.05,h*.91);c.quadraticCurveTo(w*.14,h*.9,w*.26,h*.68)
   c.bezierCurveTo(w*.36,h*.49,w*.44,h*.13,w*.54,h*.22)
   c.bezierCurveTo(w*.67,h*.32,w*.67,h*.56,w*.77,h*.6);c.quadraticCurveTo(w*.93,h*.68,w*1.1,h*.22);c.stroke()
   paint()
 }
 function paint(){
   ctx.clearRect(0,0,w,h)
   ctx.drawImage(base,0,0,w,h)
   ctx.globalCompositeOperation='lighter'
   for(let i=0;i<76;i++){
     const u=(i*.618+phase*(1+i%5*.17))%1.08,v=sin(i*3.21)
     const [x,y]=point(u,v,i%3===0?1:0)
     const gradient=ctx.createRadialGradient(x,y,0,x,y,6)
     gradient.addColorStop(0,'#d3fffccc');gradient.addColorStop(.24,'#83deff65');gradient.addColorStop(1,'#45d9ff00')
     ctx.fillStyle=gradient;ctx.fillRect(x-6,y-6,12,12)
   }
   ctx.globalCompositeOperation='source-over'
 }
 function tick(t){
   if(t-last>=33){phase+=Math.min(60,t-last)*.000065;last=t;paint()}
   frame=requestAnimationFrame(tick)
 }
 function update(){
   cancelAnimationFrame(frame)
   button.setAttribute('aria-label',paused?'Play animation':'Pause animation')
   button.querySelector('use').setAttribute('href',paused?'#play':'#pause')
   if(!paused&&visible&&!document.hidden)frame=requestAnimationFrame(tick)
 }
 button.onclick=()=>{paused=!paused;update()}
 document.addEventListener('visibilitychange',update)
 motion.onchange=()=>{paused=motion.matches;update()}
 new ResizeObserver(drawBase).observe(canvas)
 new IntersectionObserver(([entry])=>{visible=entry.isIntersecting;update()}).observe(canvas)
})()
