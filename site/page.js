const clips=[
 ['fold-clothes','Generalization','Folding a plaid shirt','00:12','Both arms fold a plaid shirt on a pink wood-grain table surrounded by distractors.'],
 ['between-references','RoboExam','Placing an object between landmarks','00:09','Visual variation. The right arm places the figure between a cylinder and a bowl on a clear table (left) and a cluttered one (right).'],
 ['stack-bowls','Generalization','Stacking bowls','00:24','The arms stack three blue bowls on a patterned surface.'],
 ['press-by-number','RoboExam','Pressing buttons by number','00:16','Behavioral variation. Compare the sequence of button presses for cards 1 and 9 (left) with cards 5 and 3 (right).'],
 ['laptop-and-headphones','Generalization','Storing headphones and a laptop','00:20','The robot handles blue headphones and a laptop on a bright pink desk.'],
 ['button-colors','RoboExam','Setting button colors','00:09','Instruction variation. The button layout stays the same, but the new color pattern changes which arm moves first.'],
 ['nesting-dolls','Generalization','Sorting nesting dolls','00:32','The robot orders red nesting dolls by size on a textured tabletop.'],
 ['classify-objects-2413','Recovery','Sorting objects','00:06','The right gripper tips the object over, approaches it again and places it in the red tray.'],
 ['organize-table-955','Recovery','Regrasping a figurine','00:14','The left gripper returns to the green figurine beside the keyboard and adjusts its angle.'],
 ['general-pickup-065','Recovery','Lifting a toppled object','00:07','The brown object falls over. The left gripper changes its approach and picks it up.'],
 ['fill-pen-holder-105','Recovery','Picking up a pen','00:06','The fingers close without the pen. The same hand realigns with the pen and lifts it toward the holder.']
]
const $=s=>document.querySelector(s)
const dialog=$('dialog'),player=$('dialog video')
function showClip([id,category,title,duration,caption]){
 $('#retry-open video')?.pause()
 player.playbackRate=1
 $('#clipTitle').textContent=title
 $('#caption').textContent=caption
 player.src='assets/videos/'+id+'.mp4'+(id==='robot-highlights'?'?v=2':'')
 dialog.showModal()
 player.play().catch(()=>{})
}
$('#exit').onclick=()=>dialog.close()
dialog.onclick=e=>{if(e.target===dialog&&e.clientX!==undefined){
 const b=dialog.getBoundingClientRect()
 if(e.clientX<b.left||e.clientX>b.right||e.clientY<b.top||e.clientY>b.bottom)dialog.close()
}}
dialog.onclose=()=>{player.pause();player.removeAttribute('src');player.load()}

let current='All', expanded=false
const expand=$('#expand')
function gallery(){
 const filtered=current==='All'?clips:clips.filter(x=>x[1]===current)
 $('#filters').querySelectorAll('button').forEach(b=>b.setAttribute('aria-pressed',b.textContent===current))
 expand.hidden=filtered.length<=6
 expand.setAttribute('aria-expanded',expanded)
 expand.textContent=expanded?'Show fewer demos':'Show all '+filtered.length+' demos'
 $('#gallery').replaceChildren(...filtered.slice(0,expanded?filtered.length:6).map(clip=>{
   const [id,category,title,time]=clip
   const el=document.createElement('button')
   el.className='tile'
   el.innerHTML='<span class="shot"><img alt="" loading="lazy" src="site/posters/'+id+'.jpg"><span class="circle"><svg><use href="#play"/></svg></span><span class="time">'+time+'</span></span><span class="meta">'+category+'</span><span class="title">'+title+'</span>'
   el.onclick=()=>showClip(clip)
   return el
 }))
}
for(const category of ['All','Recovery','Generalization','RoboExam']){
 const button=document.createElement('button')
 button.textContent=category
 button.onclick=()=>{current=category;expanded=false;gallery()}
 $('#filters').append(button)
}
expand.onclick=()=>{expanded=!expanded;gallery();if(!expanded)$('#demos').scrollIntoView()}
gallery()
$('#bench').querySelectorAll('button').forEach(button=>button.onclick=()=>{
 for(const item of $('#bench').children){
    item.setAttribute('aria-pressed',item===button)
    document.getElementById(item.getAttribute('aria-controls')).hidden=item!==button
 }
})
function menu(open){
 $('#nav').classList.toggle('open',open)
 $('#menu').setAttribute('aria-expanded',open)
}
$('#menu').onclick=()=>menu(!$('#nav').classList.contains('open'))
$('#nav').onclick=()=>menu(false)
document.addEventListener('keydown',e=>{if(e.key==='Escape')menu(false)})
