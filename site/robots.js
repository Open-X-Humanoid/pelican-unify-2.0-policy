(() => {
 const reel = $('#highlights')
 const reduced = matchMedia('(prefers-reduced-motion: reduce)')
 const chapters = Array.from($('#chapters').children)
 const instructions = document.querySelectorAll('#instruction p')
 const chapterLength = 6
 const chapterIndex = t => Math.min(chapters.length - 1, Math.floor(t / chapterLength))
 const camera = $('#camera')
 const motion = $('#motion')
 const transport = $('#sync')
 const scrub = $('#scrub')
 const pair = $('#pair')
 const status = $('#play-error')
 const sceneNames = {grid:'Gray grid', checks:'Green checks', print:'Geometric print'}
 const demos = {
   stacking: {
     intro: 'Tiangong 3.0 stacks three blocks on a black disc. The two trials start with different colors and different arms.',
     note: 'Select a color to jump to that step. Red marks the pick target and green marks the placement. Open a clip to read the full plan.',
     clips: [
       {id:'blocks-id', label:'In-domain', title:'Left arm starts', steps:[['Purple',0],['Green',101/30],['Yellow',194/30]], detail:'The left gripper places purple on the disc. The right gripper adds green, then yellow. Blue stays on the table.'},
       {id:'blocks-ood', label:'Out of distribution', title:'Right arm starts', steps:[['Orange',0],['Yellow',109/30],['Blue',179/30]], detail:'The right gripper stacks orange and yellow. The left gripper adds blue. Purple stays on the table.'}
     ]
   },
   equations: {
     intro: 'Tiangong 3.0 picks the same digit twice. On the gray table, 1 fills a missing addend. On the grid, it completes a two-digit answer.',
     note: 'The shorter clip holds its last frame for two seconds so both solutions stay visible together.',
     clips: [
       {id:'equation-id', label:'In-domain', title:'□ + 7 = 8', detail:'The left gripper chooses 1 from four green blocks to complete 1 + 7 = 8.'},
       {id:'equation-ood', label:'Out of distribution', title:'9 + 8 = □7', detail:'The right gripper places 1 in front of 7 to make 17 among multicolored blocks on a grid.'}
     ]
   },
   towel: {
     intro: 'Compare towel folding across a new layout, a reworded instruction and a recovery task. The first two use the same two folds.',
     note: 'Head-camera recordings shown at 8× speed. Open any video for individual playback.',
     clips: [
       {id:'towel-id3', label:'ID3 · Standard layout L3', title:'Two folds', detail:'Move the towel to L3. Fold the bottom edge up to the top edge, then fold the left end over to the right. A narrow blue edge remains visible after release.', source:'ID1-L3 · a14 · 01:30:39 · 32 s'},
       {id:'towel-s1', label:'S1 · Semantic OOD', title:'Align the edges', detail:'At L2, align the bottom edge with the top edge, then align the left edge with the right edge. The towel stays square after release.', source:'S1 · a4 · 16:49:12 · 28 s'},
       {id:'towel-fr1', label:'FR1 · Recovery', title:'Complete the second fold', detail:'The first fold is prepared by hand. Use the left gripper to fold the strip from left to right. The gripper withdraws around 12 s and the square holds until the end.', source:'FR1 · a1 · 14:25:47 · 31 s'}
     ]
   },
   xylophone: {
     intro: 'Follow the mallet from two cameras on the AgileX PiPER. The front view shows the reach and the wrist view shows each strike.',
     note: 'Synchronized excerpts at 4× speed, without audio. Each table surface shows a separate trial.',
     clips: [
       {id:'front', label:'Front camera', title:'Arm trajectory', detail:'The left arm picks up the mallet and moves it across the xylophone.'},
       {id:'wrist', label:'Left wrist', title:'Mallet contact', detail:'The wrist camera follows the mallet as it moves from the red bars toward the blue ones.'}
     ]
   }
 }
 let task, scene = 'grid', videos = [], steps, running = false
 let reelVisible = false, reelWanted = !reduced.matches
 let animation, version = 0
 function state(button, playing, label) {
   button.querySelector('use').setAttribute('href', playing ? '#pause' : '#play')
   button.setAttribute('aria-label', (playing ? 'Pause ' : 'Play ') + label)
 }
 function reelPlayback() {
   if (reelWanted && reelVisible && !dialog.open && !document.hidden) reel.play().catch(() => {})
   else reel.pause()
 }
 let activeChapter = -1
 function chapter() {
   const t = reel.currentTime
   const current = chapterIndex(t)
   if (current !== activeChapter) {
     activeChapter = current
     chapters.forEach((b,i) => {
       b.setAttribute('aria-pressed', i === current)
       instructions[i].setAttribute('aria-hidden', i !== current)
     })
   }
   const view = t < 12 ? 'Tiangong 3.0 · Head' : t < 15 ? 'AgileX · Front' : 'AgileX · Left wrist'
   if (camera.textContent !== view) camera.textContent = view
   chapters.forEach((b,i) => b.style.setProperty('--played', Math.max(0, Math.min(100,(t/chapterLength-i)*100)) + '%'))
 }
 reel.ontimeupdate = chapter
 reel.onseeked = chapter
 reel.onplay = () => state(motion,true,'highlights')
 reel.onpause = () => state(motion,false,'highlights')
 motion.onclick = () => { reelWanted = reel.paused; reelPlayback() }
 reduced.onchange = () => { reelWanted = !reduced.matches; reelPlayback() }
 chapters.forEach((b,i) => b.onclick = () => {
   reel.currentTime = i * chapterLength
   chapter()
   reelWanted = true
   reelPlayback()
 })
 function openVideo(title, detail, id) {
   stop()
   reel.pause()
   showClip([id, 'Real robots', title, '', detail])
 }
 const expandedInstruction = t => 'Instruction · ' + instructions[chapterIndex(t)].textContent
 $('#watch').onclick = () => openVideo('Real robot highlights · Accelerated', expandedInstruction(0), 'robot-highlights')
 player.addEventListener('timeupdate', () => {
   if (player.src !== reel.src) return
   const caption = $('#caption')
   const text = expandedInstruction(player.currentTime)
   if (caption.textContent !== text) caption.textContent = text
 })
 dialog.addEventListener('close',reelPlayback)
 new IntersectionObserver(([entry]) => {
   reelVisible = entry.intersectionRatio >= 0.5
   reelPlayback()
 },{threshold:0.5}).observe(reel)

 const seconds = t => '0:' + String(Math.floor(t)).padStart(2,'0')
 function display(t) {
   scrub.value = t
   scrub.style.setProperty('--played', 100*t/scrub.max + '%')
   $('#clock').textContent = seconds(t) + ' / ' + seconds(scrub.max)
   scrub.setAttribute('aria-valuetext', seconds(t))
   for (const step of steps) {
     step.setAttribute('aria-current', t >= step.dataset.start && t < step.dataset.end)
   }
 }
 function stop() {
   running = false
   cancelAnimationFrame(animation)
   videos.forEach(v => v.pause())
   state(transport,false,task === 'towel' ? 'towel clip' : 'both clips')
 }
 function seek(t) {
   for (const video of videos) {
     video.currentTime = Math.min(t, video.duration || t)
   }
   display(t)
 }
 function sync() {
   const [master, other] = videos
   if (!running) return
   const t = master.currentTime
   display(t)
   if (master.ended) { stop(); return }
   // Both views share a clock. Hold the last frame if one recording ends first.
   for (const other of videos.slice(1)) {
     if (!master.seeking && !other.seeking && other.readyState >= 2 && Math.abs(Math.min(t,other.duration)-other.currentTime) > .09) {
       other.currentTime = Math.min(t,other.duration)
     }
   }
   animation = requestAnimationFrame(sync)
 }
 function play() {
   if (running) return
   if (+scrub.value >= +scrub.max) seek(0)
   status.hidden = true
   running = true
   started = true
   state(transport,true,task === 'towel' ? 'towel clips' : 'both clips')
   const attempt = ++version
   Promise.all(videos.map(v => v.currentTime >= v.duration ? null : v.play())).catch(() => {
     if (!running || attempt !== version) return
     stop()
   status.textContent = 'Could not play the video. Press play to retry or open the video.'
     status.hidden = false
   })
   sync()
 }
 transport.onclick = () => running ? stop() : play()
 $('#restart').onclick = () => { stop(); seek(0); play() }
 scrub.oninput = () => { stop(); seek(+scrub.value) }
 function view(clip) {
   const isMallet = task === 'xylophone'
   const id = isMallet ? 'mallet-' + scene + '-' + clip.id : clip.id
   const panel = document.createElement('div')
   const title = clip.label + ' · ' + (isMallet ? sceneNames[scene] : clip.title)
   panel.innerHTML = '<div class="view-title"><small></small><strong></strong></div>' +
     '<button class="film"><video muted playsinline preload="none"></video>' +
     '<span class="enlarge"><svg><use href="#arrow"/></svg></span></button>'
   panel.querySelector('small').textContent = clip.label
   panel.querySelector('strong').textContent = clip.title
   const v = panel.querySelector('video')
   v.poster = 'site/posters/' + id + '.jpg'
   v.src = 'assets/videos/' + id + '.mp4'
   const button = panel.querySelector('button')
   button.setAttribute('aria-label','Open ' + title + (clip.steps ? ' with plan' : ''))
   button.onclick = () => openVideo(title, clip.detail + (isMallet ? ' Shown at 4× speed.' : ''), id)
   if (clip.source) {
     const description = document.createElement('p')
     description.className = 'clip-description'
     description.textContent = clip.detail
     const source = document.createElement('small')
     source.className = 'clip-source'
     source.textContent = clip.source
     panel.append(description, source)
   }
   videos.push(v)
   if (clip.steps) {
     const row = document.createElement('div')
     row.className = 'sequence'
     clip.steps.forEach(([color,time],i) => {
       const step = document.createElement('button')
       step.dataset.start = time
       step.dataset.end = clip.steps[i+1]?.[1] ?? Infinity
       step.dataset.color = color
       step.textContent = color
       step.setAttribute('aria-label',clip.label + ', jump to ' + color)
       step.onclick = () => { stop(); seek(time); play() }
       row.append(step)
     })
     panel.append(row)
   }
   return panel
 }
 function select(next, autoplay) {
   stop()
   videos = []
   task = next
   const demo = demos[task]
   $('#comparison').textContent = demo.intro
   $('#context').textContent = demo.note
   $('#surfaces').hidden = task !== 'xylophone'
   status.hidden = true
   for (const b of $('#tasks').children) b.setAttribute('aria-pressed',b.dataset.task === task)
   for (const b of $('#surfaces').children) b.setAttribute('aria-pressed',b.dataset.scene === scene)
   pair.dataset.task = task
   pair.replaceChildren(...demo.clips.map(view))
   steps = pair.querySelectorAll('.sequence button')
   scrub.max = task === 'towel' ? 32 : task === 'xylophone' ? 22 : 10
   if (task === 'towel') {
     const video = videos[0]
     video.addEventListener('loadedmetadata', () => {
       if (task !== 'towel' || videos[0] !== video) return
       scrub.max = video.duration
       display(video.currentTime)
     }, {once:true})
   }
   display(0)
   if (autoplay) {
     play()
     if (transport.getBoundingClientRect().bottom > innerHeight) {
       $('#tasks').scrollIntoView({block:'start'})
     }
   }
 }
 const fromURL = () => Object.hasOwn(demos, location.hash.slice(1)) ? location.hash.slice(1) : 'stacking'
 select(fromURL(),false)
 for (const button of $('#tasks').children) button.onclick = () => {
   const next = button.dataset.task
   history.replaceState(null,'','#'+next)
   select(next,true)
 }
 for (const button of $('#surfaces').children) button.onclick = () => {
   scene = button.dataset.scene
   select('xylophone',true)
 }
 addEventListener('hashchange',() => {
   if (Object.hasOwn(demos, location.hash.slice(1)) && task !== fromURL()) select(fromURL(),false)
 })
 let started = false
 new IntersectionObserver(([entry]) => {
   if (!entry.isIntersecting) stop()
   else if (entry.intersectionRatio >= .3 && !started && !reduced.matches && !dialog.open && !document.hidden) {
     started = true
     play()
   }
 },{threshold:[0,.3]}).observe(pair)
 document.addEventListener('visibilitychange',() => {
   if (document.hidden) stop()
   reelPlayback()
 })
})()
